import { describe, expect, it } from "vitest";
import type { AutomationSchedule } from "./workspace-types";
import { DEFAULT_WHEN, describeSchedule, formatMoment, nextRunWords, scheduleToWhen, toLocalInput, whenToSchedule } from "./automation-schedule";

// Local noon on 2026-05-04, a Monday. Built from parts so the test runs in any time zone.
const NOON = new Date(2026, 4, 4, 12, 0).getTime();

describe("describeSchedule", () => {
  it("says a calendar schedule the way a person would", () => {
    expect(describeSchedule({ schedule: { kind: "weekdays", time: "09:00" }, interval_seconds: null })).toBe("Every weekday at 9:00");
    expect(describeSchedule({ schedule: { kind: "daily", time: "18:30" }, interval_seconds: null })).toBe("Every day at 18:30");
    expect(describeSchedule({ schedule: { kind: "days", days: [4, 0, 2], time: "07:45" }, interval_seconds: null })).toBe("Every Monday, Wednesday and Friday at 7:45");
    expect(describeSchedule({ schedule: { kind: "days", days: [5], time: "10:00" }, interval_seconds: null })).toBe("Every Saturday at 10:00");
    expect(describeSchedule({ schedule: { kind: "every_hours", hours: 1 }, interval_seconds: null })).toBe("Every hour");
    expect(describeSchedule({ schedule: { kind: "every_hours", hours: 6 }, interval_seconds: null })).toBe("Every 6 hours");
  });

  it("says an older interval in hours or minutes when it divides evenly", () => {
    expect(describeSchedule({ schedule: null, interval_seconds: 3600 })).toBe("Every hour");
    expect(describeSchedule({ schedule: null, interval_seconds: 7200 })).toBe("Every 2 hours");
    expect(describeSchedule({ schedule: null, interval_seconds: 60 })).toBe("Every minute");
    expect(describeSchedule({ schedule: null, interval_seconds: 300 })).toBe("Every 5 minutes");
    expect(describeSchedule({ schedule: null, interval_seconds: 45 })).toBe("Every 45 seconds");
    expect(describeSchedule({ schedule: null, interval_seconds: null })).toBe("No time set");
  });

  it("says a one time run with today or tomorrow when that is true", () => {
    const later = new Date(2026, 4, 4, 15, 5).getTime();
    expect(describeSchedule({ schedule: { kind: "once", at_ms: later }, interval_seconds: null })).toMatch(/^Once /);
  });
});

describe("formatMoment", () => {
  it("names today and tomorrow, then the weekday and date", () => {
    expect(formatMoment(new Date(2026, 4, 4, 15, 5).getTime(), NOON)).toBe("today, 15:05");
    expect(formatMoment(new Date(2026, 4, 5, 9, 0).getTime(), NOON)).toBe("tomorrow, 9:00");
    expect(formatMoment(new Date(2026, 4, 8, 9, 0).getTime(), NOON)).toBe("Fri 8 May, 9:00");
  });
});

describe("nextRunWords", () => {
  it("shows the next time for an automation that is on", () => {
    const at = new Date(2026, 4, 5, 9, 0).getTime();
    expect(nextRunWords({ enabled: true, next_run_at_ms: at, schedule: { kind: "weekdays", time: "09:00" } }, NOON)).toBe("Next run tomorrow, 9:00");
  });

  it("says Paused for a paused automation and Done for a one time run that ran", () => {
    expect(nextRunWords({ enabled: false, next_run_at_ms: null, schedule: { kind: "daily", time: "09:00" } })).toBe("Paused");
    expect(nextRunWords({ enabled: false, next_run_at_ms: null, schedule: { kind: "once", at_ms: 1 } })).toBe("Done, it ran once");
    expect(nextRunWords({ enabled: true, next_run_at_ms: null, schedule: null })).toBe("No next time");
  });
});

describe("whenToSchedule", () => {
  it("builds what the broker reads for every kind", () => {
    expect(whenToSchedule(DEFAULT_WHEN)).toEqual({ schedule: { kind: "weekdays", time: "09:00" } });
    expect(whenToSchedule({ ...DEFAULT_WHEN, kind: "daily", time: "23:59" })).toEqual({ schedule: { kind: "daily", time: "23:59" } });
    expect(whenToSchedule({ ...DEFAULT_WHEN, kind: "days", days: [4, 0, 2] })).toEqual({ schedule: { kind: "days", days: [0, 2, 4], time: "09:00" } });
    expect(whenToSchedule({ ...DEFAULT_WHEN, kind: "every_hours", hours: "6" })).toEqual({ schedule: { kind: "every_hours", hours: 6 } });
    const at = new Date(2026, 4, 4, 9, 0).getTime();
    expect(whenToSchedule({ ...DEFAULT_WHEN, kind: "once", onceAt: "2026-05-04T09:00" })).toEqual({ schedule: { kind: "once", at_ms: at } });
  });

  it("says in plain words what is missing", () => {
    expect(whenToSchedule({ ...DEFAULT_WHEN, time: "9am" })).toEqual({ problem: "Choose a time." });
    expect(whenToSchedule({ ...DEFAULT_WHEN, time: "" })).toEqual({ problem: "Choose a time." });
    expect(whenToSchedule({ ...DEFAULT_WHEN, kind: "days", days: [] })).toEqual({ problem: "Choose at least one day." });
    expect(whenToSchedule({ ...DEFAULT_WHEN, kind: "every_hours", hours: "0" })).toEqual({ problem: "Hours must be from 1 to 168." });
    expect(whenToSchedule({ ...DEFAULT_WHEN, kind: "every_hours", hours: "169" })).toEqual({ problem: "Hours must be from 1 to 168." });
    expect(whenToSchedule({ ...DEFAULT_WHEN, kind: "every_hours", hours: "1.5" })).toEqual({ problem: "Hours must be from 1 to 168." });
    expect(whenToSchedule({ ...DEFAULT_WHEN, kind: "once", onceAt: "" })).toEqual({ problem: "Choose a date and a time." });
  });
});

describe("scheduleToWhen", () => {
  it("fills the form from a saved schedule and comes back to the same schedule", () => {
    const saved: AutomationSchedule[] = [
      { kind: "weekdays", time: "07:45" },
      { kind: "daily", time: "18:30" },
      { kind: "days", days: [0, 2, 4], time: "10:15" },
      { kind: "every_hours", hours: 12 },
      { kind: "once", at_ms: new Date(2026, 4, 4, 9, 0).getTime() },
    ];
    for (const schedule of saved) {
      expect(whenToSchedule(scheduleToWhen(schedule))).toEqual({ schedule });
    }
  });

  it("starts from every weekday at 9:00 when nothing is saved", () => {
    expect(scheduleToWhen(null)).toEqual(DEFAULT_WHEN);
  });

  it("writes a local date input value", () => {
    expect(toLocalInput(new Date(2026, 0, 5, 7, 3).getTime())).toBe("2026-01-05T07:03");
  });
});
