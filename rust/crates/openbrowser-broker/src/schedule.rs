//! When an automation runs next. The math is pure: the offset of the computer's zone comes in as a
//! function, so daylight saving is tested with fixed rules and no system clock.
//!
//! A time of day that does not exist (the hour that a clock skips in spring) runs at the first
//! moment after the gap. A time of day that happens twice (the hour that a clock repeats in
//! autumn) runs once, at the first of the two.

use serde_json::{json, Value};

const DAY_MS: i64 = 86_400_000;
const HOUR_MS: i64 = 3_600_000;
/// A run that was due while the computer slept still runs after waking when it is not older.
pub const MISSED_RUN_LIMIT_MS: i64 = 12 * HOUR_MS;

/// 0 is Monday and 6 is Sunday.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Schedule {
    Daily { minute_of_day: u32 },
    Weekdays { minute_of_day: u32 },
    Days { days: Vec<u8>, minute_of_day: u32 },
    EveryHours { hours: u32 },
    Once { at_ms: i64 },
}

impl Schedule {
    /// Reads the saved form: `{"kind": "weekdays", "time": "09:00"}`.
    pub fn from_value(value: &Value) -> Result<Schedule, String> {
        let kind = value["kind"].as_str().unwrap_or("");
        let minute = || minute_of_day(value["time"].as_str().unwrap_or(""));
        match kind {
            "daily" => Ok(Schedule::Daily {
                minute_of_day: minute()?,
            }),
            "weekdays" => Ok(Schedule::Weekdays {
                minute_of_day: minute()?,
            }),
            "days" => {
                let mut days: Vec<u8> = value["days"]
                    .as_array()
                    .ok_or("Choose at least one day.")?
                    .iter()
                    .filter_map(|day| day.as_u64().filter(|day| *day < 7).map(|day| day as u8))
                    .collect();
                days.sort_unstable();
                days.dedup();
                if days.is_empty() {
                    return Err("Choose at least one day.".into());
                }
                Ok(Schedule::Days {
                    days,
                    minute_of_day: minute()?,
                })
            }
            "every_hours" => {
                let hours = value["hours"].as_u64().unwrap_or(0);
                if !(1..=168).contains(&hours) {
                    return Err("Hours must be from 1 to 168.".into());
                }
                Ok(Schedule::EveryHours {
                    hours: hours as u32,
                })
            }
            "once" => {
                let at_ms = value["at_ms"]
                    .as_i64()
                    .filter(|at| *at > 0)
                    .ok_or("Choose a date and a time.")?;
                Ok(Schedule::Once { at_ms })
            }
            _ => Err(
                "Choose when to run: every day, weekdays, chosen days, every few hours or once."
                    .into(),
            ),
        }
    }

    pub fn to_value(&self) -> Value {
        match self {
            Schedule::Daily { minute_of_day } => {
                json!({"kind": "daily", "time": format_time(*minute_of_day)})
            }
            Schedule::Weekdays { minute_of_day } => {
                json!({"kind": "weekdays", "time": format_time(*minute_of_day)})
            }
            Schedule::Days {
                days,
                minute_of_day,
            } => json!({"kind": "days", "days": days, "time": format_time(*minute_of_day)}),
            Schedule::EveryHours { hours } => json!({"kind": "every_hours", "hours": hours}),
            Schedule::Once { at_ms } => json!({"kind": "once", "at_ms": at_ms}),
        }
    }

    fn runs_on(&self, weekday: u8) -> bool {
        match self {
            Schedule::Daily { .. } => true,
            Schedule::Weekdays { .. } => weekday < 5,
            Schedule::Days { days, .. } => days.contains(&weekday),
            _ => false,
        }
    }

    fn minute(&self) -> Option<u32> {
        match self {
            Schedule::Daily { minute_of_day }
            | Schedule::Weekdays { minute_of_day }
            | Schedule::Days { minute_of_day, .. } => Some(*minute_of_day),
            _ => None,
        }
    }
}

fn minute_of_day(text: &str) -> Result<u32, String> {
    let bad = || "Write the time like 09:00.".to_string();
    let (hour, minute) = text.split_once(':').ok_or_else(bad)?;
    let (hour, minute): (u32, u32) = (
        hour.parse().map_err(|_| bad())?,
        minute.parse().map_err(|_| bad())?,
    );
    if hour > 23 || minute > 59 || text.len() != 5 {
        return Err(bad());
    }
    Ok(hour * 60 + minute)
}

fn format_time(minute_of_day: u32) -> String {
    format!("{:02}:{:02}", minute_of_day / 60, minute_of_day % 60)
}

/// The calendar day of a count of days since 1970-01-01, and its weekday (0 is Monday).
fn weekday_of(day: i64) -> u8 {
    // 1970-01-01 was a Thursday, which is 3.
    (day + 3).rem_euclid(7) as u8
}

/// The moment, in UTC milliseconds, of a local time of day on a local day. `offset_of` gives the
/// offset of the zone, in seconds east of UTC, at a UTC moment.
fn local_moment(day: i64, minute_of_day: u32, offset_of: &impl Fn(i64) -> i64) -> i64 {
    let local_ms = day * DAY_MS + i64::from(minute_of_day) * 60_000;
    // The offset changes at most once near a given local time, so two offsets bound the answer.
    let before = offset_of(local_ms - 86_400_000) * 1000;
    let after = offset_of(local_ms + 86_400_000) * 1000;
    let early = local_ms - before;
    let late = local_ms - after;
    let (low, high) = if early <= late {
        (early, late)
    } else {
        (late, early)
    };
    if before == after {
        return early;
    }
    let valid_low = offset_of(low) * 1000 == local_ms - low;
    let valid_high = offset_of(high) * 1000 == local_ms - high;
    match (valid_low, valid_high) {
        // The time happens twice: the first one.
        (true, true) | (true, false) => low,
        (false, true) => high,
        // The time does not exist: the first moment after the gap, where the offset changes.
        (false, false) => first_moment_after_change(low, high, offset_of),
    }
}

/// The first moment in `(low, high]` where the offset differs from the offset at `low`. The
/// offset changes once between the two.
fn first_moment_after_change(low: i64, high: i64, offset_of: &impl Fn(i64) -> i64) -> i64 {
    let before = offset_of(low);
    let (mut last_before, mut first_after) = (low, high);
    while first_after - last_before > 1 {
        let middle = last_before + (first_after - last_before) / 2;
        if offset_of(middle) == before {
            last_before = middle;
        } else {
            first_after = middle;
        }
    }
    first_after
}

/// The first run after `after_ms`. `None` when a one time run is over.
pub fn next_run(
    schedule: &Schedule,
    after_ms: i64,
    offset_of: &impl Fn(i64) -> i64,
) -> Option<i64> {
    match schedule {
        Schedule::EveryHours { hours } => Some(after_ms + i64::from(*hours) * HOUR_MS),
        Schedule::Once { at_ms } => (*at_ms > after_ms).then_some(*at_ms),
        _ => {
            let minute = schedule.minute()?;
            let start_day = (after_ms + offset_of(after_ms) * 1000).div_euclid(DAY_MS) - 1;
            // A week and two days cover every chosen weekday and a change of zone.
            (start_day..start_day + 10).find_map(|day| {
                if !schedule.runs_on(weekday_of(day)) {
                    return None;
                }
                let moment = local_moment(day, minute, offset_of);
                (moment > after_ms).then_some(moment)
            })
        }
    }
}

/// What to do with a run that was due at `due_ms` when the broker looks at `now_ms`.
#[derive(Debug, PartialEq, Eq)]
pub enum Due {
    NotYet,
    /// Run now.
    Run,
    /// The run is older than the limit: skip it and wait for the next one.
    Skip,
}

pub fn due(due_ms: i64, now_ms: i64) -> Due {
    if due_ms > now_ms {
        Due::NotYet
    } else if now_ms - due_ms <= MISSED_RUN_LIMIT_MS {
        Due::Run
    } else {
        Due::Skip
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // 2026-01-05 is a Monday. Days since 1970-01-01 for a date are computed by this helper.
    fn day(year: i64, month: i64, day: i64) -> i64 {
        // Howard Hinnant's days_from_civil.
        let y = if month <= 2 { year - 1 } else { year };
        let era = y.div_euclid(400);
        let yoe = y - era * 400;
        let doy = (153 * (month + if month > 2 { -3 } else { 9 }) + 2) / 5 + day - 1;
        let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
        era * 146_097 + doe - 719_468
    }

    fn utc(year: i64, month: i64, d: i64, hour: i64, minute: i64) -> i64 {
        day(year, month, d) * DAY_MS + hour * HOUR_MS + minute * 60_000
    }

    fn fixed(seconds: i64) -> impl Fn(i64) -> i64 {
        move |_| seconds
    }

    /// New York in 2026: UTC-5, and UTC-4 from 2026-03-08 07:00 UTC to 2026-11-01 06:00 UTC.
    fn new_york(at_ms: i64) -> i64 {
        if at_ms >= utc(2026, 3, 8, 7, 0) && at_ms < utc(2026, 11, 1, 6, 0) {
            -4 * 3600
        } else {
            -5 * 3600
        }
    }

    #[test]
    fn the_weekday_helper_knows_that_2026_01_05_is_a_monday() {
        assert_eq!(weekday_of(day(2026, 1, 5)), 0);
        assert_eq!(weekday_of(day(2026, 1, 4)), 6);
        assert_eq!(weekday_of(day(1970, 1, 1)), 3);
    }

    #[test]
    fn a_daily_run_is_today_when_the_time_has_not_come_and_tomorrow_when_it_has_passed() {
        let schedule = Schedule::Daily {
            minute_of_day: 9 * 60,
        };
        let zone = fixed(0);
        assert_eq!(
            next_run(&schedule, utc(2026, 1, 5, 8, 0), &zone),
            Some(utc(2026, 1, 5, 9, 0))
        );
        assert_eq!(
            next_run(&schedule, utc(2026, 1, 5, 9, 0), &zone),
            Some(utc(2026, 1, 6, 9, 0))
        );
        assert_eq!(
            next_run(&schedule, utc(2026, 1, 5, 23, 59), &zone),
            Some(utc(2026, 1, 6, 9, 0))
        );
    }

    #[test]
    fn weekdays_skip_saturday_and_sunday() {
        let schedule = Schedule::Weekdays {
            minute_of_day: 9 * 60,
        };
        let zone = fixed(0);
        // Friday 2026-01-09 after 9:00 goes to Monday 2026-01-12.
        assert_eq!(
            next_run(&schedule, utc(2026, 1, 9, 10, 0), &zone),
            Some(utc(2026, 1, 12, 9, 0))
        );
        // Saturday goes to Monday as well.
        assert_eq!(
            next_run(&schedule, utc(2026, 1, 10, 0, 0), &zone),
            Some(utc(2026, 1, 12, 9, 0))
        );
    }

    #[test]
    fn chosen_days_run_only_on_those_days() {
        let schedule = Schedule::Days {
            days: vec![1, 3],
            minute_of_day: 18 * 60 + 30,
        };
        let zone = fixed(0);
        // Monday 2026-01-05 noon: the next chosen day is Tuesday.
        assert_eq!(
            next_run(&schedule, utc(2026, 1, 5, 12, 0), &zone),
            Some(utc(2026, 1, 6, 18, 30))
        );
        // Tuesday evening after 18:30: Thursday.
        assert_eq!(
            next_run(&schedule, utc(2026, 1, 6, 19, 0), &zone),
            Some(utc(2026, 1, 8, 18, 30))
        );
        // Thursday evening: the next Tuesday, six days on.
        assert_eq!(
            next_run(&schedule, utc(2026, 1, 8, 19, 0), &zone),
            Some(utc(2026, 1, 13, 18, 30))
        );
    }

    #[test]
    fn every_few_hours_counts_from_the_last_run() {
        let schedule = Schedule::EveryHours { hours: 6 };
        assert_eq!(
            next_run(&schedule, utc(2026, 1, 5, 8, 0), &fixed(0)),
            Some(utc(2026, 1, 5, 14, 0))
        );
    }

    #[test]
    fn a_one_time_run_is_over_after_its_time() {
        let schedule = Schedule::Once {
            at_ms: utc(2026, 1, 5, 9, 0),
        };
        assert_eq!(
            next_run(&schedule, utc(2026, 1, 5, 8, 0), &fixed(0)),
            Some(utc(2026, 1, 5, 9, 0))
        );
        assert_eq!(next_run(&schedule, utc(2026, 1, 5, 9, 0), &fixed(0)), None);
    }

    #[test]
    fn the_local_time_of_the_zone_decides_the_day_east_of_utc() {
        // Tokyo is UTC+9 all year. 09:00 in Tokyo on 2026-01-06 is 00:00 UTC on 2026-01-06.
        let schedule = Schedule::Daily {
            minute_of_day: 9 * 60,
        };
        assert_eq!(
            next_run(&schedule, utc(2026, 1, 5, 20, 0), &fixed(9 * 3600)),
            Some(utc(2026, 1, 6, 0, 0))
        );
    }

    #[test]
    fn the_local_time_of_the_zone_decides_the_day_west_of_utc() {
        // Los Angeles in January is UTC-8. 09:00 there is 17:00 UTC.
        let schedule = Schedule::Daily {
            minute_of_day: 9 * 60,
        };
        assert_eq!(
            next_run(&schedule, utc(2026, 1, 5, 16, 0), &fixed(-8 * 3600)),
            Some(utc(2026, 1, 5, 17, 0))
        );
        // A weekday rule uses the local weekday: Monday 01:00 UTC is still Sunday in Los Angeles.
        let weekdays = Schedule::Weekdays {
            minute_of_day: 9 * 60,
        };
        assert_eq!(
            next_run(&weekdays, utc(2026, 1, 5, 1, 0), &fixed(-8 * 3600)),
            Some(utc(2026, 1, 5, 17, 0)),
            "Sunday evening in Los Angeles: the next weekday 9:00 is Monday 17:00 UTC"
        );
    }

    #[test]
    fn a_time_keeps_its_local_hour_across_the_spring_change() {
        // 09:00 in New York is 14:00 UTC before the change and 13:00 UTC after it.
        let schedule = Schedule::Daily {
            minute_of_day: 9 * 60,
        };
        assert_eq!(
            next_run(&schedule, utc(2026, 3, 7, 15, 0), &new_york),
            Some(utc(2026, 3, 8, 13, 0)),
            "the day of the change, 09:00 is already daylight time"
        );
        assert_eq!(
            next_run(&schedule, utc(2026, 3, 6, 15, 0), &new_york),
            Some(utc(2026, 3, 7, 14, 0))
        );
    }

    #[test]
    fn a_time_that_the_clock_skips_runs_at_the_first_moment_after_the_gap() {
        // On 2026-03-08 the clocks in New York go from 02:00 to 03:00. 02:30 does not exist.
        let schedule = Schedule::Daily {
            minute_of_day: 2 * 60 + 30,
        };
        // 03:00 daylight time is 07:00 UTC.
        assert_eq!(
            next_run(&schedule, utc(2026, 3, 8, 0, 0), &new_york),
            Some(utc(2026, 3, 8, 7, 0))
        );
    }

    #[test]
    fn a_time_that_the_clock_repeats_runs_once_at_the_first() {
        // On 2026-11-01 the clocks in New York go from 02:00 back to 01:00. 01:30 happens twice:
        // at 05:30 UTC (daylight time) and at 06:30 UTC (standard time). Only the first runs.
        let schedule = Schedule::Daily {
            minute_of_day: 60 + 30,
        };
        let first = next_run(&schedule, utc(2026, 11, 1, 0, 0), &new_york).unwrap();
        assert_eq!(first, utc(2026, 11, 1, 5, 30));
        let after = next_run(&schedule, first, &new_york).unwrap();
        assert_eq!(
            after,
            utc(2026, 11, 2, 6, 30),
            "the repeated 01:30 does not run again"
        );
    }

    #[test]
    fn a_run_that_is_due_runs_and_one_that_is_too_old_is_skipped() {
        let now = utc(2026, 1, 5, 20, 0);
        assert_eq!(due(now + 1, now), Due::NotYet);
        assert_eq!(due(now, now), Due::Run);
        assert_eq!(due(now - MISSED_RUN_LIMIT_MS, now), Due::Run);
        assert_eq!(due(now - MISSED_RUN_LIMIT_MS - 1, now), Due::Skip);
    }

    #[test]
    fn saved_schedules_read_and_write_the_same_form() {
        for saved in [
            json!({"kind": "daily", "time": "09:00"}),
            json!({"kind": "weekdays", "time": "07:45"}),
            json!({"kind": "days", "days": [0, 2, 4], "time": "18:30"}),
            json!({"kind": "every_hours", "hours": 6}),
            json!({"kind": "once", "at_ms": 1_800_000_000_000i64}),
        ] {
            let schedule = Schedule::from_value(&saved).unwrap();
            assert_eq!(schedule.to_value(), saved);
        }
    }

    #[test]
    fn a_saved_schedule_that_makes_no_sense_is_refused_in_words() {
        let words = |value: Value| Schedule::from_value(&value).unwrap_err();
        assert_eq!(
            words(json!({"kind": "daily", "time": "9:00"})),
            "Write the time like 09:00."
        );
        assert_eq!(
            words(json!({"kind": "daily", "time": "24:00"})),
            "Write the time like 09:00."
        );
        assert_eq!(
            words(json!({"kind": "days", "days": [], "time": "09:00"})),
            "Choose at least one day."
        );
        assert_eq!(
            words(json!({"kind": "days", "days": [9], "time": "09:00"})),
            "Choose at least one day."
        );
        assert_eq!(
            words(json!({"kind": "every_hours", "hours": 0})),
            "Hours must be from 1 to 168."
        );
        assert_eq!(words(json!({"kind": "once"})), "Choose a date and a time.");
        assert!(words(json!({"kind": "monthly"})).starts_with("Choose when to run"));
    }

    #[test]
    fn chosen_days_are_sorted_and_kept_once() {
        let schedule =
            Schedule::from_value(&json!({"kind": "days", "days": [4, 0, 4, 2], "time": "09:00"}))
                .unwrap();
        assert_eq!(schedule.to_value()["days"], json!([0, 2, 4]));
    }
}
