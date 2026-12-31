use crate::nodes::Modality;
use crate::time::{
    CivilDateTime, EdtfQualifier, TimePoint, UnplacedDate, UnplacedTime, ZoneOffset,
};

use super::resolve::civil_from_nanos;

const SECOND: i128 = 1_000_000_000;
const DAY: i128 = 86_400 * SECOND;
/// The furthest a stated month and day may lie from the reference year, covering 29 February.
const MAX_YEAR_STEPS: i32 = 8;

/// Which occurrence of a date stated without a year a fact refers to.
///
/// - Contract "Neria signed it on March 3", written 2026-05-01 → `not_after` → 2026-03-03.
/// - Ticket "Deploy on March 3", written 2026-05-01 → `not_before` → 2027-03-03.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum YearSide {
    /// The latest occurrence on or before the reference day.
    NotAfter,
    /// The earliest occurrence on or after the reference day.
    NotBefore,
}

impl YearSide {
    /// The occurrence a fact of this modality refers to: what already holds or would have
    /// held lies on or before the reference; plans, forecasts, wishes and rules lie on or
    /// after it. A mere possibility does not choose a side.
    ///
    /// - Chat "Mia called on May 2" → `actual` → `not_after`.
    /// - Legal filing "Serve notice by May 2" → `required` → `not_before`.
    #[must_use]
    pub const fn for_modality(modality: Modality) -> Option<Self> {
        match modality {
            Modality::Actual | Modality::Counterfactual => Some(Self::NotAfter),
            Modality::Expected
            | Modality::Intended
            | Modality::Scheduled
            | Modality::Desired
            | Modality::Required
            | Modality::Permitted
            | Modality::Recommended => Some(Self::NotBefore),
            Modality::Possible | Modality::Asked => None,
        }
    }
}

/// Gives a yearless EDTF date (`XXXX-MM`, `XXXX-MM-DD`, optionally with a clock) the year of
/// its nearest occurrence on `side` of the reference time, read in `offset` when one is
/// known and in UTC otherwise. The result is qualified uncertain (`?`, or `%` when the value
/// was approximate) because the year is inferred rather than stated.
///
/// Returns `None` for a value that states its year, is not a single yearless date, or has no
/// occurrence near the reference.
///
/// - Clinical note "rash began on 03-03", written 2026-05-01 → `XXXX-03-03` → `2026-03-03?`.
/// - Lease "renewal due in March", written 2026-05-01, scheduled → `XXXX-03` → `2027-03?`.
#[must_use]
pub fn year_from_reference(
    value: &str,
    reference: TimePoint,
    offset: Option<ZoneOffset>,
    side: YearSide,
) -> Option<Box<str>> {
    let time = UnplacedTime::parse(value)?;
    let (month, day) = match time.date() {
        UnplacedDate::MonthDay { month, day } => (month, Some(day)),
        UnplacedDate::Month(month) => (month, None),
        UnplacedDate::Weekday(_) | UnplacedDate::DayOfMonth(_) => return None,
    };
    let (year, reference_month, reference_day) = reference_date(reference, offset)?;
    let stated = (month, day.unwrap_or(1));
    let reference = (reference_month, day.map_or(1, |_| reference_day));
    let (mut candidate, step) = match side {
        YearSide::NotAfter if stated <= reference => (year, -1),
        YearSide::NotAfter => (year - 1, -1),
        YearSide::NotBefore if stated >= reference => (year, 1),
        YearSide::NotBefore => (year + 1, 1),
    };
    let qualifier = time
        .qualifier()
        .map_or(EdtfQualifier::Uncertain, EdtfQualifier::and_uncertain);
    for _ in 0..MAX_YEAR_STEPS {
        if CivilDateTime::new(candidate, month, day.unwrap_or(1), 0, 0, 0, 0).is_ok() {
            if !(0..=9999).contains(&candidate) {
                return None;
            }
            let date = match day {
                Some(day) => format!("{candidate:04}-{month:02}-{day:02}"),
                None => format!("{candidate:04}-{month:02}"),
            };
            return Some(placed(&date, time.clock(), Some(qualifier)));
        }
        candidate += step;
    }
    None
}

/// Gives a day named only by its weekday (`XXXX-WXX-D`, `D` the ISO weekday: Monday 1 …
/// Sunday 7, optionally with a clock) the date of its occurrence on `side` of the reference
/// day, read in `offset` when one is known and in UTC otherwise. The reference day itself is
/// never that occurrence: a day the source names by its weekday alone is not the day it was
/// said in. A clock and a qualifier the value carries are kept.
///
/// Returns `None` for any other value.
///
/// - Maintenance log "The pump was serviced on Friday", written Friday 2026-12-18, `actual` →
///   `not_after` → `2026-12-11`.
/// - Ward note "Physio is on Monday at 10:00", written Thursday 2026-12-17, `scheduled` →
///   `not_before` → `2026-12-21T10:00`.
#[must_use]
pub fn weekday_from_reference(
    value: &str,
    reference: TimePoint,
    offset: Option<ZoneOffset>,
    side: YearSide,
) -> Option<Box<str>> {
    let time = UnplacedTime::parse(value)?;
    let UnplacedDate::Weekday(weekday) = time.date() else {
        return None;
    };
    let weekday = i64::from(weekday.iso());
    let (year, month, day) = reference_date(reference, offset)?;
    let midnight = CivilDateTime::new(year, month, day, 0, 0, 0, 0).ok()?;
    let days = i64::try_from(midnight.utc_nanos().div_euclid(DAY)).ok()?;
    // 1970-01-01 is a Thursday, ISO weekday 4.
    let reference_weekday = (days + 3).rem_euclid(7) + 1;
    let step = match side {
        YearSide::NotAfter => -((reference_weekday - weekday - 1).rem_euclid(7) + 1),
        YearSide::NotBefore => (weekday - reference_weekday - 1).rem_euclid(7) + 1,
    };
    let (year, month, day) = civil_from_nanos(i128::from(days + step) * DAY)?.date();
    Some(placed(
        &format!("{year:04}-{month:02}-{day:02}"),
        time.clock(),
        time.qualifier(),
    ))
}

/// The EDTF value of `date` at `clock`, qualified by `qualifier`.
fn placed(date: &str, clock: Option<&str>, qualifier: Option<EdtfQualifier>) -> Box<str> {
    let mut value = String::from(date);
    if let Some(clock) = clock {
        value.push('T');
        value.push_str(clock);
    }
    if let Some(qualifier) = qualifier {
        value.push(qualifier.symbol());
    }
    value.into_boxed_str()
}

fn reference_date(reference: TimePoint, offset: Option<ZoneOffset>) -> Option<(i32, u8, u8)> {
    match reference {
        TimePoint::Civil(civil) => Some(civil.date()),
        TimePoint::Instant(nanos) => {
            let shift = i128::from(offset.map_or(0, ZoneOffset::seconds_east)) * SECOND;
            civil_from_nanos(nanos.checked_add(shift)?).map(CivilDateTime::date)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(day: &str) -> TimePoint {
        let field = |range: std::ops::Range<usize>| day[range].parse::<u8>().unwrap();
        let civil = CivilDateTime::new(
            day[..4].parse().unwrap(),
            field(5..7),
            field(8..10),
            15,
            48,
            0,
            0,
        )
        .unwrap();
        TimePoint::Instant(civil.utc_nanos())
    }

    #[test]
    fn a_weekday_resolves_to_its_occurrence_before_or_after_the_day_it_was_said() {
        // (written, named weekday, side, day): maintenance, clinical, logistics, legal.
        for (written, weekday, side, expected) in [
            // Friday 2026-12-18: "the pump was serviced on Friday" is last week's Friday.
            ("2026-12-18", 5, YearSide::NotAfter, "2026-12-11"),
            // Thursday 2026-12-17: "the patient fell on Tuesday".
            ("2026-12-17", 2, YearSide::NotAfter, "2026-12-15"),
            // Thursday: "the truck was unloaded on Thursday" is a week ago.
            ("2026-12-17", 4, YearSide::NotAfter, "2026-12-10"),
            // Thursday: "the hearing is on Monday" is the coming Monday.
            ("2026-12-17", 1, YearSide::NotBefore, "2026-12-21"),
            // Friday: "the audit is on Friday" is next week's Friday.
            ("2026-12-18", 5, YearSide::NotBefore, "2026-12-25"),
            // Wednesday 2026-12-30, across a year end: "delivery on Saturday".
            ("2026-12-30", 6, YearSide::NotBefore, "2027-01-02"),
        ] {
            assert_eq!(
                weekday_from_reference(&format!("XXXX-WXX-{weekday}"), at(written), None, side)
                    .as_deref(),
                Some(expected),
                "{written} {weekday} {side:?}"
            );
        }
    }

    #[test]
    fn only_a_weekday_form_is_resolved() {
        for value in [
            "XXXX-03-03",
            "2026-12-18",
            "XXXX-WXX-0",
            "XXXX-WXX-8",
            "XXXX-WXX-55",
        ] {
            assert_eq!(
                weekday_from_reference(value, at("2026-12-18"), None, YearSide::NotAfter),
                None,
                "{value}"
            );
        }
    }
}
