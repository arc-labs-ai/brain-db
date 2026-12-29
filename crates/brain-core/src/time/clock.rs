use super::{CivilDateTime, ZoneOffset};

const SECOND: i128 = 1_000_000_000;
const MINUTE: i128 = 60 * SECOND;

/// A time of day as ISO 8601 writes it after a `T`: `hh:mm`, `hh:mm:ss` or `hh:mm:ss.f`
/// (`,` also separates the fraction, up to nine digits), optionally followed by `Z` or a
/// UTC offset `±hh[:mm]`. Its width is the unit of its last written digit.
///
/// - Chat "standup at 9:30" → `09:30`, one minute wide.
/// - System event "backup at 02:00 UTC" → `02:00Z`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ClockTime {
    hour: u8,
    minute: u8,
    second: u8,
    nanosecond: u32,
    width_nanos: i128,
    offset: Option<ZoneOffset>,
}

impl ClockTime {
    /// The time of day `value` names; `None` for anything that is not one (`25:00`, `10:61`,
    /// `10`).
    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        let (clock, offset) = if let Some(clock) = value.strip_suffix('Z') {
            (clock, Some(ZoneOffset::UTC))
        } else if let Some(position) = value.find(['+', '-']) {
            let (clock, suffix) = value.split_at(position);
            let sign = if suffix.starts_with('-') { -1 } else { 1 };
            let suffix = &suffix[1..];
            let (hour, minute) = suffix.split_once(':').unwrap_or((suffix, "00"));
            let (hour, minute) = (digits(hour, 2)?, digits(minute, 2)?);
            if minute >= 60 {
                return None;
            }
            let seconds = sign * (i32::from(hour) * 3600 + i32::from(minute) * 60);
            (clock, Some(ZoneOffset::from_seconds(seconds).ok()?))
        } else {
            (value, None)
        };

        let mut fields = clock.split(':');
        let hour = digits(fields.next()?, 2)?;
        let minute = digits(fields.next()?, 2)?;
        let (second, nanosecond, width_nanos) = match fields.next() {
            None => (0, 0, MINUTE),
            Some(second) => {
                if fields.next().is_some() {
                    return None;
                }
                match second.split_once(['.', ',']) {
                    Some((second, fraction)) => {
                        if fraction.is_empty()
                            || fraction.len() > 9
                            || !fraction.bytes().all(|byte| byte.is_ascii_digit())
                        {
                            return None;
                        }
                        let scale = 10_i128.pow(fraction.len() as u32);
                        let nanos = fraction.parse::<i128>().ok()? * SECOND / scale;
                        (
                            digits(second, 2)?,
                            u32::try_from(nanos).ok()?,
                            SECOND / scale,
                        )
                    }
                    None => (digits(second, 2)?, 0, SECOND),
                }
            }
        };
        CivilDateTime::new(2000, 1, 1, hour, minute, second, nanosecond).ok()?;
        Some(Self {
            hour,
            minute,
            second,
            nanosecond,
            width_nanos,
            offset,
        })
    }

    #[must_use]
    pub const fn hour(self) -> u8 {
        self.hour
    }

    #[must_use]
    pub const fn minute(self) -> u8 {
        self.minute
    }

    #[must_use]
    pub const fn second(self) -> u8 {
        self.second
    }

    #[must_use]
    pub const fn nanosecond(self) -> u32 {
        self.nanosecond
    }

    /// The span of the last written unit, in nanoseconds: a minute for `hh:mm`, a second for
    /// `hh:mm:ss`, a tenth of a second for `hh:mm:ss.f`.
    #[must_use]
    pub const fn width_nanos(self) -> i128 {
        self.width_nanos
    }

    /// The UTC offset the clock states, when it states one.
    #[must_use]
    pub const fn offset(self) -> Option<ZoneOffset> {
        self.offset
    }
}

fn digits(value: &str, len: usize) -> Option<u8> {
    (value.len() == len && value.bytes().all(|byte| byte.is_ascii_digit()))
        .then(|| value.parse().ok())
        .flatten()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_clock_names_a_time_of_day_to_its_last_written_unit() {
        let clock = ClockTime::parse("10:15:30.25+05:30").unwrap();
        assert_eq!((clock.hour(), clock.minute(), clock.second()), (10, 15, 30));
        assert_eq!(clock.nanosecond(), 250_000_000);
        assert_eq!(clock.width_nanos(), SECOND / 100);
        assert_eq!(
            clock.offset(),
            Some(ZoneOffset::from_seconds(5 * 3600 + 30 * 60).unwrap())
        );
        assert_eq!(ClockTime::parse("02:00Z").unwrap().width_nanos(), MINUTE);
        for value in ["25:00", "10:61", "10", "10:00:00:00", "10:00:00.", "9:30"] {
            assert_eq!(ClockTime::parse(value), None, "{value}");
        }
    }
}
