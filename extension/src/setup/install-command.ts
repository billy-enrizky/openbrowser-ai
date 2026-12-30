export const INSTALL_SH_COMMAND = "curl -fsSL https://openbrowser.me/install.sh | bash";

export const WINDOWS_DOWNLOAD_URL = "https://openbrowser.me/download/windows";
export const WINDOWS_DOWNLOAD_FILE_NAME = "OpenBrowser-Setup.exe";

function currentExtensionId(): string {
  try {
    const id = globalThis.chrome?.runtime?.id;
    return typeof id === "string" && /^[a-p]{32}$/.test(id) ? id : "";
  } catch {
    return "";
  }
}

/** The one-line installer. The setup page adds the extension id so macOS does not need
 * to let Terminal read Chrome's profile folder. */
export function installShCommand(extensionId: string = currentExtensionId()): string {
  return extensionId ? `${INSTALL_SH_COMMAND} -s -- --extension-id ${extensionId}` : INSTALL_SH_COMMAND;
}
