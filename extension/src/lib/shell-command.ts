/// The arguments that run a typed command in the shell of the computer with the broker.
export function shellArgv(platform: string | undefined, command: string): string[] {
  return platform === "windows"
    ? ["powershell.exe", "-NoProfile", "-Command", command]
    : ["/bin/sh", "-c", command];
}
