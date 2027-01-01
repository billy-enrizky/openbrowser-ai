//! The offset of this computer's time zone at a moment, so "every weekday at 9:00" means 9:00 on
//! the clock of the person and follows the daylight saving changes.

/// Seconds east of UTC at the UTC moment `utc_ms`. Returns 0 when the system cannot say.
pub fn offset_seconds(utc_ms: i64) -> i64 {
    system_offset(utc_ms).unwrap_or(0)
}

#[cfg(unix)]
fn system_offset(utc_ms: i64) -> Option<i64> {
    let seconds = utc_ms.div_euclid(1000) as libc::time_t;
    // SAFETY: `localtime_r` writes only into the `tm` that is passed and keeps no pointer.
    let mut parts: libc::tm = unsafe { std::mem::zeroed() };
    let filled = unsafe { libc::localtime_r(&seconds, &mut parts) };
    (!filled.is_null()).then_some(parts.tm_gmtoff as i64)
}

#[cfg(windows)]
fn system_offset(utc_ms: i64) -> Option<i64> {
    use windows_sys::Win32::Foundation::{FILETIME, SYSTEMTIME};
    use windows_sys::Win32::System::Time::{
        FileTimeToSystemTime, SystemTimeToFileTime, SystemTimeToTzSpecificLocalTime,
    };

    /// 100 nanosecond ticks from 1601-01-01 to 1970-01-01 are 11,644,473,600 seconds.
    const EPOCH_GAP_SECONDS: i64 = 11_644_473_600;
    let ticks = (utc_ms.div_euclid(1000) + EPOCH_GAP_SECONDS).checked_mul(10_000_000)?;
    if ticks < 0 {
        return None;
    }
    let file_time = FILETIME {
        dwLowDateTime: (ticks & 0xFFFF_FFFF) as u32,
        dwHighDateTime: (ticks >> 32) as u32,
    };
    let mut universal = SYSTEMTIME::default();
    let mut local = SYSTEMTIME::default();
    let mut local_file_time = FILETIME {
        dwLowDateTime: 0,
        dwHighDateTime: 0,
    };
    // SAFETY: every pointer is to a value on this stack, and a null zone means the zone that the
    // computer uses now.
    let worked = unsafe {
        FileTimeToSystemTime(&file_time, &mut universal) != 0
            && SystemTimeToTzSpecificLocalTime(std::ptr::null(), &universal, &mut local) != 0
            && SystemTimeToFileTime(&local, &mut local_file_time) != 0
    };
    if !worked {
        return None;
    }
    let local_ticks = (i64::from(local_file_time.dwHighDateTime) << 32)
        | i64::from(local_file_time.dwLowDateTime);
    Some((local_ticks - ticks) / 10_000_000)
}

#[cfg(not(any(unix, windows)))]
fn system_offset(_utc_ms: i64) -> Option<i64> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_offset_is_a_real_zone_offset_in_winter_and_in_summer() {
        // 2026-01-15 12:00 UTC and 2026-07-15 12:00 UTC.
        for utc_ms in [1_768_478_400_000_i64, 1_784_116_800_000_i64] {
            let offset = offset_seconds(utc_ms);
            assert!(
                (-12 * 3600..=14 * 3600).contains(&offset),
                "offset {offset} at {utc_ms}"
            );
            assert_eq!(offset % 900, 0, "zones move in steps of 15 minutes");
        }
    }

    #[test]
    fn a_moment_before_1970_still_gets_an_answer_or_zero() {
        let offset = offset_seconds(-86_400_000);
        assert!((-12 * 3600..=14 * 3600).contains(&offset), "{offset}");
    }
}
