export type SetupPlatform = "mac" | "windows" | "linux";

export function detectPlatform(source?: { platform?: string; userAgent?: string }): SetupPlatform {
  const nav = source ?? (typeof navigator !== "undefined" ? navigator : undefined);
  const text = `${nav?.platform ?? ""} ${nav?.userAgent ?? ""}`;
  if (/Win/i.test(text)) return "windows";
  if (/Linux|X11/i.test(text)) return "linux";
  return "mac";
}
