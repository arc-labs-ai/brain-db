use crate::nodes::Modality;
use crate::time::{CivilDateTime, TimePoint, ZoneOffset};

use super::resolve::civil_from_nanos;

const SECOND: i128 = 1_000_000_000;
/// The furthest a stated month and day may lie from the reference year, covering 29 February.
const MAX_YEAR_STEPS: i32 = 8;

/// Which occurrence of a date stated without a year a fact refers to.
///
/// - Contract "Maria signed it on March 3", written 2026-05-01 → `not_after` → 2026-03-03.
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
            Modality::Possible => None,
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
    let rest = value.strip_prefix("XXXX-")?;
    let (body, qualifier) = match rest.as_bytes().last() {
        Some(b'?') => (rest.strip_suffix('?')?, '?'),
        Some(b'~' | b'%') => (&rest[..rest.len() - 1], '%'),
        _ => (rest, '?'),
    };
    if body.contains('/') {
        return None;
    }
    let date = body.split_once('T').map_or(body, |(date, _)| date);
    let mut fields = date.split('-');
    let month = two_digits(fields.next()?)?;
    let day = match fields.next() {
        Some(day) => Some(two_digits(day)?),
        None => None,
    };
    if fields.next().is_some() {
        return None;
    }
    let (year, reference_month, reference_day) = reference_date(reference, offset)?;
    let stated = (month, day.unwrap_or(1));
    let reference = (reference_month, day.map_or(1, |_| reference_day));
    let (mut candidate, step) = match side {
        YearSide::NotAfter if stated <= reference => (year, -1),
        YearSide::NotAfter => (year - 1, -1),
        YearSide::NotBefore if stated >= reference => (year, 1),
        YearSide::NotBefore => (year + 1, 1),
    };
    for _ in 0..MAX_YEAR_STEPS {
        if CivilDateTime::new(candidate, month, day.unwrap_or(1), 0, 0, 0, 0).is_ok() {
            return (0..=9999)
                .contains(&candidate)
                .then(|| format!("{candidate:04}-{body}{qualifier}").into_boxed_str());
        }
        candidate += step;
    }
    None
}

fn two_digits(value: &str) -> Option<u8> {
    (value.len() == 2 && value.bytes().all(|byte| byte.is_ascii_digit()))
        .then(|| value.parse().ok())
        .flatten()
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
