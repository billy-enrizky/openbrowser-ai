const STEPS: [Intl.RelativeTimeFormatUnit, number][] = [
  ["year", 31_536_000_000],
  ["month", 2_592_000_000],
  ["week", 604_800_000],
  ["day", 86_400_000],
  ["hour", 3_600_000],
  ["minute", 60_000],
];

/** "yesterday", "3 hours ago", "in 2 days". */
export function relativeTime(ms: number, now = Date.now()): string {
  const words = new Intl.RelativeTimeFormat("en", { numeric: "auto" });
  const [unit, size] = STEPS.find(([, step]) => Math.abs(ms - now) >= step) ?? ["second", 1000];
  return unit === "second" ? "just now" : words.format(Math.trunc((ms - now) / size), unit);
}
