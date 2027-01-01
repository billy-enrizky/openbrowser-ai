import { describe, expect, it } from "vitest";
import { commandNote, endedByItself, isTypingCommand, terminalBusy, typedCommand } from "./typed-command";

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

  it("has a line for each state", () => {
    expect(commandNote("free")).toBe("Runs in the Terminal tab after you approve it.");
    expect(commandNote("waiting")).toBe("A command is waiting for approval in the Terminal tab.");
    expect(commandNote("running")).toBe("A command is running in the Terminal tab. Stop it first.");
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
