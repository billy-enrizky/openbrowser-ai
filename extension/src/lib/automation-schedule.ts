import type { Automation, AutomationResult, AutomationSchedule } from "./workspace-types";

/** Monday is 0 and Sunday is 6, the same as the broker. */
export const DAY_NAMES = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"] as const;
export const DAY_SHORT = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"] as const;

export type WhenKind = "daily" | "weekdays" | "days" | "every_hours" | "once";

export const WHEN_CHOICES: Array<{ kind: WhenKind; label: string }> = [
  { kind: "weekdays", label: "Every weekday" },
  { kind: "daily", label: "Every day" },
  { kind: "days", label: "On chosen days" },
  { kind: "every_hours", label: "Every few hours" },
  { kind: "once", label: "Once" },
];

export interface WhenForm {
  kind: WhenKind;
  time: string;
  days: number[];
  hours: string;
  /** A local date and time as a date input writes it: 2026-05-04T09:00 */
  onceAt: string;
}

export const DEFAULT_WHEN: WhenForm = { kind: "weekdays", time: "09:00", days: [0, 1, 2, 3, 4], hours: "6", onceAt: "" };

export function whenToSchedule(form: WhenForm): { schedule: AutomationSchedule } | { problem: string } {
  const time = /^([01]\d|2[0-3]):[0-5]\d$/.test(form.time) ? form.time : null;
  switch (form.kind) {
    case "daily":
    case "weekdays":
      return time ? { schedule: { kind: form.kind, time } } : { problem: "Choose a time." };
    case "days":
      if (form.days.length === 0) return { problem: "Choose at least one day." };
      return time ? { schedule: { kind: "days", days: [...form.days].sort((a, b) => a - b), time } } : { problem: "Choose a time." };
    case "every_hours": {
      const hours = Number(form.hours);
      if (!Number.isInteger(hours) || hours < 1 || hours > 168) return { problem: "Hours must be from 1 to 168." };
      return { schedule: { kind: "every_hours", hours } };
    }
    case "once": {
      const at = form.onceAt ? new Date(form.onceAt).getTime() : Number.NaN;
      if (!Number.isFinite(at)) return { problem: "Choose a date and a time." };
      return { schedule: { kind: "once", at_ms: at } };
    }
  }
}

/** The form that matches a saved schedule, so a change starts from what is saved. */
export function scheduleToWhen(schedule: AutomationSchedule | null | undefined): WhenForm {
  if (!schedule) return { ...DEFAULT_WHEN };
  switch (schedule.kind) {
    case "daily":
    case "weekdays":
      return { ...DEFAULT_WHEN, kind: schedule.kind, time: schedule.time };
    case "days":
      return { ...DEFAULT_WHEN, kind: "days", days: schedule.days, time: schedule.time };
    case "every_hours":
      return { ...DEFAULT_WHEN, kind: "every_hours", hours: String(schedule.hours) };
    case "once":
      return { ...DEFAULT_WHEN, kind: "once", onceAt: toLocalInput(schedule.at_ms) };
  }
}

function pad(value: number): string {
  return String(value).padStart(2, "0");
}

export function toLocalInput(ms: number): string {
  const date = new Date(ms);
  return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())}T${pad(date.getHours())}:${pad(date.getMinutes())}`;
}

function dayList(days: number[]): string {
  const names = [...days].sort((a, b) => a - b).map((day) => DAY_NAMES[day] ?? "");
  if (names.length <= 1) return names.join("");
  return `${names.slice(0, -1).join(", ")} and ${names[names.length - 1]}`;
}

/** "Every weekday at 9:00", the way a person says it. Times use the 24 hour clock as typed. */
export function describeSchedule(automation: Pick<Automation, "schedule" | "interval_seconds">): string {
  const schedule = automation.schedule;
  if (!schedule) {
    const seconds = automation.interval_seconds ?? 0;
    if (seconds <= 0) return "No time set";
    if (seconds % 3600 === 0) return seconds === 3600 ? "Every hour" : `Every ${seconds / 3600} hours`;
    if (seconds % 60 === 0) return seconds === 60 ? "Every minute" : `Every ${seconds / 60} minutes`;
    return `Every ${seconds} seconds`;
  }
  const trimmed = (time: string) => time.replace(/^0/, "");
  switch (schedule.kind) {
    case "daily":
      return `Every day at ${trimmed(schedule.time)}`;
    case "weekdays":
      return `Every weekday at ${trimmed(schedule.time)}`;
    case "days":
      return `Every ${dayList(schedule.days)} at ${trimmed(schedule.time)}`;
    case "every_hours":
      return schedule.hours === 1 ? "Every hour" : `Every ${schedule.hours} hours`;
    case "once":
      return `Once ${formatMoment(schedule.at_ms)}`;
  }
}

/** A moment in the person's own time zone, for example "Mon 4 May, 9:00". */
export function formatMoment(ms: number, now: number = Date.now()): string {
  const date = new Date(ms);
  const time = `${date.getHours()}:${pad(date.getMinutes())}`;
  const today = new Date(now);
  const sameDay = (a: Date, b: Date) => a.getFullYear() === b.getFullYear() && a.getMonth() === b.getMonth() && a.getDate() === b.getDate();
  if (sameDay(date, today)) return `today, ${time}`;
  const tomorrow = new Date(today);
  tomorrow.setDate(today.getDate() + 1);
  if (sameDay(date, tomorrow)) return `tomorrow, ${time}`;
  const month = date.toLocaleString("en-US", { month: "short" });
  return `${DAY_SHORT[(date.getDay() + 6) % 7]} ${date.getDate()} ${month}, ${time}`;
}

export function nextRunWords(automation: Pick<Automation, "enabled" | "next_run_at_ms" | "schedule">, now: number = Date.now()): string {
  if (!automation.enabled) {
    return automation.schedule?.kind === "once" ? "Done, it ran once" : "Paused";
  }
  if (automation.next_run_at_ms === null || automation.next_run_at_ms === undefined) return "No next time";
  return `Next run ${formatMoment(automation.next_run_at_ms, now)}`;
}

export const RESULT_WORDS: Record<AutomationResult, string> = {
  "waiting for approval": "Waiting for your answer",
  working: "Working now",
  done: "Done",
  stopped: "Stopped",
  failed: "Did not finish",
  gone: "Record removed",
};
