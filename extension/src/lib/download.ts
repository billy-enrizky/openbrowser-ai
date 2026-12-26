export function sanitizeDownloadName(name: string, fallback = "download.bin"): string {
  const leaf = name.replaceAll("\\", "/").split("/").pop() ?? "";
  const cleaned = Array.from(leaf)
    .filter((char) => {
      const code = char.codePointAt(0) ?? 0;
      return code >= 32 && code !== 127 && char !== "<" && char !== ">" && char !== ":" && char !== '"' && char !== "|" && char !== "?" && char !== "*";
    })
    .join("")
    .replace(/^\.+/, "")
    .trim();
  return (cleaned || fallback).slice(0, 160);
}

export function saveBlob(filename: string, blob: Blob): void {
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = sanitizeDownloadName(filename);
  anchor.rel = "noopener";
  anchor.style.display = "none";
  document.body.appendChild(anchor);
  try {
    anchor.click();
  } finally {
    anchor.remove();
    globalThis.setTimeout(() => URL.revokeObjectURL(url), 0);
  }
}
