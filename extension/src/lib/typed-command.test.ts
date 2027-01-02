import { describe, expect, it } from "vitest";
import type { ThreadMessage } from "./workspace-types";
import {
  belongsToTerminalTab,
  commandNote,
  endedByItself,
  endWords,
  isCommandMessage,
  isTypingCommand,
  resultOf,
  runningCommand,
  succeeded,
  terminalBusy,
  typedCommand,
} from "./typed-command";

function message(kind: string, metadata: Record<string, unknown>, content = ""): ThreadMessage {
  return { message_id: `${kind}-${String(metadata.command_id)}`, thread_id: "t", role: "user", kind, content, metadata, ts: 0 };
}
const command = (id: string) => message("command", { command_id: id }, `echo ${id}`);
const result = (id: string, extra: Record<string, unknown> = {}) => message("command_output", { command_id: id, exit_code: 0, ...extra });

describe("typed command", () => {
  it("reads the command after the exclamation mark", () => {
    expect(typedCommand("!ls -la")).toBe("ls -la");
    expect(typedCommand("  ! git status  ")).toBe("git status");
    expect(typedCommand("!echo hi!")).toBe("echo hi!");
  });

  it("keeps a multi line command whole", () => {
    expect(typedCommand("!echo a\necho b")).toBe("echo a\necho b");
  });

  it("does not read a question or a later exclamation mark as a command", () => {
    expect(typedCommand("what does ! do")).toBeNull();
    expect(typedCommand("hello!")).toBeNull();
    expect(typedCommand("")).toBeNull();
  });

  it("has no command to run when nothing follows the mark", () => {
    expect(typedCommand("!")).toBeNull();
    expect(typedCommand("!   ")).toBeNull();
  });

  it("knows the box holds a command as soon as the mark is typed", () => {
    expect(isTypingCommand("!")).toBe(true);
    expect(isTypingCommand("  !ls")).toBe(true);
    expect(isTypingCommand("ls !")).toBe(false);
    expect(isTypingCommand("")).toBe(false);
  });
});

describe("what the Terminal tab is busy with", () => {
  const request = { request_id: "r" };
  const terminal = { terminal_id: "t" };
  const stop = { exit_code: 0 };

  it("is free with no command", () => {
    expect(terminalBusy({ terminal: null, terminalRequest: null, stop: null })).toBe("free");
  });

  it("is waiting while a request has no answer", () => {
    expect(terminalBusy({ terminal: null, terminalRequest: request, stop: null })).toBe("waiting");
  });

  it("is running once the command started, even if the request is still held", () => {
    expect(terminalBusy({ terminal, terminalRequest: request, stop: null })).toBe("running");
    expect(terminalBusy({ terminal, terminalRequest: null, stop: null })).toBe("running");
  });

  it("is free again when the command stopped and left its receipt", () => {
    expect(terminalBusy({ terminal, terminalRequest: request, stop })).toBe("free");
    expect(terminalBusy({ terminal: null, terminalRequest: request, stop })).toBe("free");
  });

});

describe("the commands of a thread", () => {
  it("names a command message and its result, and nothing else", () => {
    expect(isCommandMessage(command("a"))).toBe(true);
    expect(isCommandMessage(result("a"))).toBe(true);
    expect(isCommandMessage(message("chat", {}))).toBe(false);
    expect(isCommandMessage(message("side", {}))).toBe(false);
  });

  it("finds the command that has no result yet", () => {
    expect(runningCommand([])).toBeNull();
    expect(runningCommand([command("a")])?.metadata.command_id).toBe("a");
    expect(runningCommand([command("a"), result("a")])).toBeNull();
    expect(runningCommand([command("a"), result("a"), command("b")])?.metadata.command_id).toBe("b");
    // A result that arrives before its command in the list still closes that command.
    expect(runningCommand([result("a"), command("a")])).toBeNull();
    expect(runningCommand([message("chat", {}, "hello")])).toBeNull();
  });

  it("pairs a command with its own result only", () => {
    const messages = [command("a"), result("b"), result("a", { exit_code: 1 })];
    expect(resultOf(messages[0], messages)?.metadata.exit_code).toBe(1);
    expect(resultOf(command("c"), messages)).toBeNull();
    expect(resultOf(message("command", {}), messages)).toBeNull();
  });

  it("says how a command ended in plain words", () => {
    expect(endWords(result("a"))).toBe("Done");
    expect(endWords(result("a", { exit_code: 2 }))).toBe("Failed with code 2");
    expect(endWords(result("a", { exit_code: null, stopped: true }))).toBe("You stopped it");
    expect(endWords(result("a", { exit_code: null, timed_out: true }))).toBe("It ran too long and was ended");
    expect(endWords(result("a", { exit_code: null, error: "no such program" }))).toBe("no such program");
    expect(endWords(result("a", { exit_code: null }))).toBe("Ended");
  });

  it("counts only a clean exit as success", () => {
    expect(succeeded(result("a"))).toBe(true);
    expect(succeeded(result("a", { exit_code: 1 }))).toBe(false);
    expect(succeeded(result("a", { stopped: true }))).toBe(false);
    expect(succeeded(result("a", { timed_out: true }))).toBe(false);
    expect(succeeded(result("a", { error: "x" }))).toBe(false);
  });

  it("has a line for each state of the box", () => {
    expect(commandNote(false)).toBe("Runs now on your computer. The agent reads what it prints.");
    expect(commandNote(true)).toBe("A command is running. Stop it first.");
  });
});

describe("which program the Terminal tab shows", () => {
  it("shows the commands that the Terminal tab started itself", () => {
    expect(belongsToTerminalTab({ kind: "user" })).toBe(true);
    expect(belongsToTerminalTab({ kind: "user", surface: "terminal-tab" })).toBe(true);
    expect(belongsToTerminalTab(undefined)).toBe(true);
  });

  it("leaves an agent run to its thread", () => {
    expect(belongsToTerminalTab({ kind: "agent-run" })).toBe(false);
  });

  it("leaves a command typed in a thread to that thread", () => {
    expect(belongsToTerminalTab({ kind: "user", surface: "thread-command", thread_id: "t", command_id: "c" })).toBe(false);
  });
});

describe("a command that ends by itself", () => {
  const running = { terminal: { terminal_id: "t-1" }, stop: null };

  it("frees the tab when the command that ended is the one on screen", () => {
    expect(endedByItself(running, "t-1")).toBe(true);
  });

  it("leaves the tab alone when another command ended", () => {
    expect(endedByItself(running, "t-2")).toBe(false);
    expect(endedByItself(running, "")).toBe(false);
  });

  it("leaves the tab alone when nothing is on screen", () => {
    expect(endedByItself({ terminal: null, stop: null }, "t-1")).toBe(false);
  });

  it("keeps the receipt of a command the person stopped", () => {
    expect(endedByItself({ terminal: { terminal_id: "t-1" }, stop: { exit_code: 0 } }, "t-1")).toBe(false);
  });
});
