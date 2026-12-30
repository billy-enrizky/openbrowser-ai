export const RUNTIME_NOT_INSTALLED = "runtime_not_installed";
export const RUNTIME_FORBIDDEN = "runtime_forbidden";
const NOT_INSTALLED_MESSAGE = "OpenBrowser needs to be installed.";
export const FORBIDDEN_MESSAGE = "OpenBrowser is installed, but this extension is not allowed to use it. Run the install line again.";

/// Chrome reports a missing native host and a manifest that does not list this extension
/// only through these two messages.
export function nativeHostFailure(message: string | undefined): { ok: false; code?: string; error: string } {
  if (message?.includes("native messaging host not found")) {
    return { ok: false, code: RUNTIME_NOT_INSTALLED, error: NOT_INSTALLED_MESSAGE };
  }
  if (message && /forbidden|not allowed/i.test(message)) {
    return { ok: false, code: RUNTIME_FORBIDDEN, error: FORBIDDEN_MESSAGE };
  }
  return { ok: false, error: message || "OpenBrowser could not start." };
}
