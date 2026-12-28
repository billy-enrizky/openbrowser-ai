import type { SetupPlatform } from "./platform";

export const INSTALL_SH_COMMAND = "curl -fsSL https://openbrowser.me/install.sh | bash";

export const DOWNLOAD_URLS: Record<Exclude<SetupPlatform, "mac">, string> = {
  windows: "https://openbrowser.me/download/windows",
  linux: "https://openbrowser.me/download/linux",
};

export const DOWNLOAD_FILE_NAMES: Record<Exclude<SetupPlatform, "mac">, string> = {
  windows: "OpenBrowser-Setup.exe",
  linux: "openbrowser-installer",
};
