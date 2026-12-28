export const RUNTIME_NOT_INSTALLED = "runtime_not_installed";
const NOT_INSTALLED_MESSAGE = "OpenBrowser needs to be installed.";

/// Chrome reports a missing native host only through this message.
export function nativeHostFailure(message: string | undefined): { ok: false; code?: string; error: string } {
  if (message?.includes("native messaging host not found")) {
    return { ok: false, code: RUNTIME_NOT_INSTALLED, error: NOT_INSTALLED_MESSAGE };
  }
  return { ok: false, error: message || "OpenBrowser could not start." };
}
