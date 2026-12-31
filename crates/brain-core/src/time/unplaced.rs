use std::fmt;

use super::{CivilDateTime, ClockTime, Weekday};

/// A leap year: a month and day stated without a year is valid when some year has it.
const LEAP_YEAR: i32 = 2000;

/// The qualifier an EDTF value carries at its end: `?` uncertain, `~` approximate, `%` both.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EdtfQualifier {
    Uncertain,
    Approximate,
    UncertainApproximate,
}

impl EdtfQualifier {
    /// Splits `value` into the value it qualifies and its qualifier, when it carries one.
    #[must_use]
    pub fn split(value: &str) -> (&str, Option<Self>) {
        let qualifier = match value.as_bytes().last() {
            Some(b'?') => Self::Uncertain,
            Some(b'~') => Self::Approximate,
            Some(b'%') => Self::UncertainApproximate,
            _ => return (value, None),
        };
        (&value[..value.len() - 1], Some(qualifier))
    }

    #[must_use]
    pub const fn uncertain(self) -> bool {
        matches!(self, Self::Uncertain | Self::UncertainApproximate)
    }

    #[must_use]
    pub const fn approximate(self) -> bool {
        matches!(self, Self::Approximate | Self::UncertainApproximate)
    }

    /// This qualifier, uncertain as well: what a value says once part of it is inferred.
    #[must_use]
    pub const fn and_uncertain(self) -> Self {
        match self {
            Self::Uncertain => Self::Uncertain,
            Self::Approximate | Self::UncertainApproximate => Self::UncertainApproximate,
        }
    }

    #[must_use]
    pub const fn symbol(self) -> char {
        match self {
            Self::Uncertain => '?',
            Self::Approximate => '~',
            Self::UncertainApproximate => '%',
        }
    }
}

impl fmt::Display for EdtfQualifier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.symbol())
    }
}

/// A date that states no year, in its EDTF / ISO 8601 form with the year written `XXXX`.
/// It names a day or month that recurs in every year, so it holds no single position on the
/// timeline by itself.
///
/// - Ward rota "physio is on Tuesday" → `XXXX-WXX-2` → [`Self::Weekday`].
/// - Lease "rent is due on the 15th" → `XXXX-XX-15` → [`Self::DayOfMonth`].
/// - Contract "signed on March 3" → `XXXX-03-03` → [`Self::MonthDay`].
/// - Lease "renewal in March" → `XXXX-03` → [`Self::Month`].
///
/// [`Self::parse`] admits only a day of the month 1–31, a month 1–12 and a month and day
/// that some year has (02-29 included).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum UnplacedDate {
    /// A day named by its ISO 8601 weekday, its week unstated (`XXXX-WXX-D`, Monday 1 …
    /// Sunday 7).
    Weekday(Weekday),
    /// A day of the month, its month unstated (`XXXX-XX-DD`).
    DayOfMonth(u8),
    /// A month and day (`XXXX-MM-DD`).
    MonthDay { month: u8, day: u8 },
    /// A month (`XXXX-MM`).
    Month(u8),
}

impl UnplacedDate {
    /// The unplaced date the EDTF date `date` (no clock, no qualifier) names; `None` for a
    /// date that states its year, its week, a sign, or a day or month no calendar has.
    #[must_use]
    pub fn parse(date: &str) -> Option<Self> {
        let mut fields = date.split('-');
        if !unstated(fields.next()?, 4) {
            return None;
        }
        let month = fields.next()?;
        let day = fields.next();
        if fields.next().is_some() {
            return None;
        }
        if let Some(week) = month.strip_prefix('W') {
            if !unstated(week, 2) {
                return None;
            }
            return digits(day?, 1)
                .and_then(Weekday::from_iso)
                .map(Self::Weekday);
        }
        if unstated(month, 2) {
            return digits(day?, 2)
                .filter(|day| (1..=31).contains(day))
                .map(Self::DayOfMonth);
        }
        let month = digits(month, 2).filter(|month| (1..=12).contains(month))?;
        let Some(day) = day else {
            return Some(Self::Month(month));
        };
        let day = digits(day, 2)?;
        CivilDateTime::new(LEAP_YEAR, month, day, 0, 0, 0, 0).ok()?;
        Some(Self::MonthDay { month, day })
    }

    /// Whether the date names one day rather than a month.
    #[must_use]
    pub const fn names_one_day(self) -> bool {
        !matches!(self, Self::Month(_))
    }
}

/// An EDTF value whose date is an [`UnplacedDate`]: the date, the [`ClockTime`] written after
/// its `T` when it names a day, and the qualifier at its end.
///
/// - Maintenance log "serviced on Friday at 10:00" → `XXXX-WXX-5T10:00`.
/// - Clinical note "rash began around March 3" → `XXXX-03-03~`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct UnplacedTime<'a> {
    date: UnplacedDate,
    clock: Option<&'a str>,
    qualifier: Option<EdtfQualifier>,
}

impl<'a> UnplacedTime<'a> {
    /// The unplaced time `value` names; `None` for any other value, an interval or a clock that
    /// is no time of day included.
    #[must_use]
    pub fn parse(value: &'a str) -> Option<Self> {
        let (value, qualifier) = EdtfQualifier::split(value);
        if value.contains('/') {
            return None;
        }
        let (date, clock) = match value.split_once('T') {
            Some((date, clock)) => (date, Some(clock)),
            None => (value, None),
        };
        let date = UnplacedDate::parse(date)?;
        if let Some(clock) = clock {
            ClockTime::parse(clock)?;
            if !date.names_one_day() {
                return None;
            }
        }
        Some(Self {
            date,
            clock,
            qualifier,
        })
    }

    #[must_use]
    pub const fn date(&self) -> UnplacedDate {
        self.date
    }

    /// The clock as written after the date's `T`, without the `T`: a valid [`ClockTime`].
    #[must_use]
    pub const fn clock(&self) -> Option<&'a str> {
        self.clock
    }

    #[must_use]
    pub const fn qualifier(&self) -> Option<EdtfQualifier> {
        self.qualifier
    }
}

/// Whether `field` is `len` unstated digits (`X`).
fn unstated(field: &str, len: usize) -> bool {
    field.len() == len && field.bytes().all(|byte| byte == b'X')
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
    fn an_unplaced_date_names_a_weekday_a_day_of_the_month_a_month_and_day_or_a_month() {
        for (date, expected) in [
            ("XXXX-WXX-1", UnplacedDate::Weekday(Weekday::Monday)),
            ("XXXX-WXX-7", UnplacedDate::Weekday(Weekday::Sunday)),
            ("XXXX-XX-15", UnplacedDate::DayOfMonth(15)),
            ("XXXX-XX-31", UnplacedDate::DayOfMonth(31)),
            ("XXXX-02-29", UnplacedDate::MonthDay { month: 2, day: 29 }),
            ("XXXX-03", UnplacedDate::Month(3)),
        ] {
            assert_eq!(UnplacedDate::parse(date), Some(expected), "{date}");
        }
    }

    #[test]
    fn a_stated_week_or_year_a_sign_or_a_day_no_calendar_has_is_not_unplaced() {
        for date in [
            "XXXX-W05-2",
            "XXXX-WXX-0",
            "XXXX-WXX-8",
            "XXXX-WXX-55",
            "XXXX-wXX-2",
            "XXXX-WX-2",
            "XXXX-WXX",
            "-XXXX-WXX-2",
            "XXXX-XX-00",
            "XXXX-XX-32",
            "XXXX-XX-5",
            "XXXX-XX",
            "XXXX-XX-XX",
            "XXXX-02-30",
            "XXXX-13",
            "XXXX-03-XX",
            "2026-WXX-2",
            "2026-03-03",
            "XXX-03-03",
            "XXXX-03-03-01",
        ] {
            assert_eq!(UnplacedDate::parse(date), None, "{date}");
        }
    }

    #[test]
    fn an_unplaced_time_keeps_its_clock_and_qualifier() {
        let time = UnplacedTime::parse("XXXX-WXX-5T10:00?").unwrap();
        assert_eq!(time.date(), UnplacedDate::Weekday(Weekday::Friday));
        assert_eq!(time.clock(), Some("10:00"));
        assert_eq!(time.qualifier(), Some(EdtfQualifier::Uncertain));
        let time = UnplacedTime::parse("XXXX-03-03~").unwrap();
        assert_eq!(time.clock(), None);
        assert_eq!(time.qualifier(), Some(EdtfQualifier::Approximate));
        // A month has no time of day, and an interval is no single time.
        assert_eq!(UnplacedTime::parse("XXXX-03T10:00"), None);
        assert_eq!(UnplacedTime::parse("XXXX-03-01/XXXX-03-05"), None);
        assert_eq!(UnplacedTime::parse("XXXX-WXX-5T25:00"), None);
    }
}
