use brain_core::nodes::assertion::MAX_SLOT_SPAN_BYTES;
use brain_core::nodes::assertion_derivation::{AdmissionDiagnosticKind, ComposeReason, FactField};
use brain_core::nodes::{
    weekday_from_reference, year_from_reference, AssertionTime, AssertionTimeBound,
    AssertionTimeError, CreatedAt, Modality, ReferenceTime, YearSide, Zone,
};
use brain_core::time::{Span, TimePoint, TimePrecision, ZoneOffset};
use time::{Date, Month, PrimitiveDateTime, Time, UtcOffset};
use AdmissionDiagnosticKind::{
    TimeActualAfterCreatedAt, TimeDurationMismatch, TimeInvalidEdtf, TimePrecisionMismatch,
    TimeUnsplitRange, TimeYearFromReference,
};
use FactField::{Anchor, Precision};

/// A fact's time after validation against its quote, precision, durations and the source
/// reference time.
///
/// A time that fails validation never refuses the fact: it degrades to its cited text with
/// an unknown value, and `note` names why. A date stated without a year takes its year from
/// the reference time when the fact's modality picks a side, and a day named only by its
/// weekday (`XXXX-WXX-D`) takes its date the same way.
pub struct FactTime {
    value: AssertionTime,
    note: Option<TimeNote>,
}

/// A typed receipt note about a fact time and the time field it concerns.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TimeNote {
    pub kind: AdmissionDiagnosticKind,
    pub field: FactField,
}

impl TimeNote {
    const fn new(kind: AdmissionDiagnosticKind, field: FactField) -> Self {
        Self { kind, field }
    }
}

impl FactTime {
    /// Refuses only a time quote that cannot be stored as a citation.
    pub fn new(
        value: Option<Box<str>>,
        precision: Box<str>,
        anchor: Option<Box<str>>,
        quote: Option<(&str, Span)>,
        reference: Option<&ReferenceTime>,
        modality: Modality,
        durations: impl Iterator<Item = i128>,
    ) -> Result<Self, ComposeReason> {
        let zone = value
            .as_deref()
            .and_then(written_offset)
            .or_else(|| reference.and_then(|reference| created_offset(reference.at())))
            .map_or(Zone::Floating, Zone::Offset);
        let (value, dated) = match (value, reference, YearSide::for_modality(modality)) {
            (Some(value), Some(reference), Some(side)) => {
                let at = reference.at();
                // A day named by its weekday alone takes its date from the reference by
                // the fact's modality, like a date stated without a year.
                if let Some(day) =
                    weekday_from_reference(&value, at.value(), created_offset(at), side)
                {
                    (Some(day), false)
                } else {
                    match year_from_reference(&value, at.value(), created_offset(at), side) {
                        Some(dated) => (Some(dated), true),
                        None => (Some(value), false),
                    }
                }
            }
            (value, _, _) => (value, false),
        };
        match checked(
            value,
            &precision,
            anchor.as_deref(),
            quote,
            &zone,
            reference.map(ReferenceTime::at),
            modality,
            durations,
        ) {
            Ok(time) => time
                .with_explanation(precision, anchor, reference.map(ReferenceTime::basis))
                .map(|value| Self {
                    value,
                    note: dated.then_some(TimeNote::new(TimeYearFromReference, FactField::Value)),
                })
                .or_else(|_| {
                    degraded(
                        quote,
                        zone,
                        anchor_explanation(None),
                        TimePrecisionMismatch,
                        Precision,
                    )
                }),
            Err(Fault::Citation) => Err(ComposeReason::MalformedCitation),
            Err(Fault::Time(kind, field)) => {
                degraded(quote, zone, anchor_explanation(anchor), kind, field)
            }
        }
    }

    pub fn into_parts(self) -> (AssertionTime, Option<TimeNote>) {
        (self.value, self.note)
    }
}

enum Fault {
    Citation,
    Time(AdmissionDiagnosticKind, FactField),
}

/// The fact time as cited text with an unknown value and the model's explanation.
fn degraded(
    quote: Option<(&str, Span)>,
    zone: Zone,
    anchor: Option<Box<str>>,
    kind: AdmissionDiagnosticKind,
    field: FactField,
) -> Result<FactTime, ComposeReason> {
    let value = AssertionTime::new(
        quote.map(|(text, _)| text.into()),
        quote.map(|(_, span)| span),
        None,
        TimePrecision::Unknown,
        zone,
        quote.is_some_and(|(text, _)| super::fact_quantity::is_approximate(text)),
        None,
    )
    .and_then(|time| time.with_explanation("unknown".into(), anchor, None))
    .map_err(|_| ComposeReason::MalformedCitation)?;
    Ok(FactTime {
        value,
        note: Some(TimeNote::new(kind, field)),
    })
}

/// The model's anchor explanation when it fits an explanation, dropped otherwise.
fn anchor_explanation(anchor: Option<Box<str>>) -> Option<Box<str>> {
    anchor.filter(|anchor| !anchor.trim().is_empty() && anchor.len() <= MAX_SLOT_SPAN_BYTES)
}

#[allow(clippy::too_many_arguments)]
fn checked(
    value: Option<Box<str>>,
    precision: &str,
    anchor: Option<&str>,
    quote: Option<(&str, Span)>,
    zone: &Zone,
    reference: Option<&CreatedAt>,
    modality: Modality,
    durations: impl Iterator<Item = i128>,
) -> Result<AssertionTime, Fault> {
    let interval = value.as_deref().and_then(|value| value.split_once('/'));
    let bounding = precision == "unknown_within_range";
    let mismatch = |field| Fault::Time(TimePrecisionMismatch, field);
    if precision.trim().is_empty() {
        return Err(mismatch(Precision));
    }
    if value.is_none() && precision != "unknown" {
        return Err(mismatch(Precision));
    }
    if value.is_none() && anchor.is_none_or(|s| s.trim().is_empty()) {
        return Err(mismatch(Anchor));
    }
    if bounding && !interval.is_some_and(|(first, last)| closed(first) && closed(last)) {
        return Err(mismatch(FactField::Value));
    }
    let granularity = match precision {
        "unknown" => TimePrecision::Unknown,
        "unknown_within_range" => TimePrecision::UnknownWithinRange,
        "year" => TimePrecision::Year,
        "season" => TimePrecision::Season,
        "month" => TimePrecision::Month,
        "week" => TimePrecision::Week,
        "day" => TimePrecision::Day,
        "part_of_day" => TimePrecision::PartOfDay,
        "hour" => TimePrecision::Hour,
        "minute" => TimePrecision::Minute,
        "second" => TimePrecision::Second,
        "nanosecond" | "nanos" => TimePrecision::Nanos,
        _ => endpoint_precision(value.as_deref().unwrap_or_default()),
    };
    let time = AssertionTime::new(
        quote.map(|(text, _)| text.into()),
        quote.map(|(_, span)| span),
        value.clone(),
        granularity,
        zone.clone(),
        quote.is_some_and(|(text, _)| super::fact_quantity::is_approximate(text)),
        None,
    )
    .map_err(|error| match error {
        AssertionTimeError::Text | AssertionTimeError::CitationText => Fault::Citation,
        _ => Fault::Time(TimeInvalidEdtf, FactField::Value),
    })?;
    let degrade = |kind| Err(Fault::Time(kind, FactField::Value));
    let start = value
        .as_deref()
        .and_then(|value| interval.map(|(first, _)| first).or(Some(value)));
    let end = interval.map(|(_, last)| last);
    let first = start.and_then(|value| endpoint(value, zone));
    let last = end.and_then(|value| endpoint(value, zone));

    if let (Some(first), Some(last)) = (first, last) {
        if !bounding {
            let observed = if start.is_some_and(is_day) && end.is_some_and(is_day) {
                let inclusive = !anchor.is_some_and(|anchor| {
                    anchor
                        .split(|ch: char| !ch.is_alphanumeric())
                        .any(|word| word.eq_ignore_ascii_case("within"))
                });
                difference(last.lower, first.lower)
                    .map(|elapsed| elapsed + i128::from(inclusive) * DAY)
            } else if start.is_some_and(is_timestamp) && end.is_some_and(is_timestamp) {
                difference(last.lower, first.lower)
            } else {
                None
            };
            let mut durations = durations;
            if let (Some(observed), Some(expected)) = (observed, durations.next()) {
                if durations.all(|other| other == expected) && observed != expected {
                    return degrade(TimeDurationMismatch);
                }
            }
        }
    }
    if let Some(reference) = reference {
        let origin = reference.value();
        let later =
            |endpoint: Endpoint| difference(endpoint.lower, origin).is_some_and(|delta| delta > 0);
        match modality {
            // An actual fact cannot start after it was said; a period that has
            // started and runs on ("closed until Friday", "since Monday until
            // the 20th") is actual and keeps its stated end.
            Modality::Actual if first.is_some_and(later) => {
                return degrade(TimeActualAfterCreatedAt);
            }
            Modality::Intended | Modality::Scheduled
                if !bounding
                    && last.is_some_and(later)
                    && first.is_some_and(|first| {
                        difference(origin, first.upper).is_some_and(|delta| delta > 0)
                    }) =>
            {
                return degrade(TimeUnsplitRange);
            }
            _ => {}
        }
    }
    Ok(time)
}

const DAY: i128 = 86_400_000_000_000;

fn closed(value: &str) -> bool {
    !matches!(value, "" | "..")
}

fn is_day(value: &str) -> bool {
    value.len() == 10 && !value.contains('X')
}

fn is_timestamp(value: &str) -> bool {
    value.contains('T')
}

fn endpoint_precision(value: &str) -> TimePrecision {
    let first = value
        .split('/')
        .find(|value| closed(value))
        .unwrap_or_default()
        .trim_end_matches(['?', '~', '%']);
    if let Some((_, clock)) = first.split_once('T') {
        let clock = clock.split(['Z', '+', '-']).next().unwrap_or_default();
        return if clock.contains('.') {
            TimePrecision::Nanos
        } else if clock.len() > 5 {
            TimePrecision::Second
        } else {
            TimePrecision::Minute
        };
    }
    match first.len() {
        4 => TimePrecision::Year,
        7 => TimePrecision::Month,
        _ => TimePrecision::Day,
    }
}

#[derive(Clone, Copy)]
struct Endpoint {
    lower: TimePoint,
    upper: TimePoint,
}

fn endpoint(value: &str, zone: &Zone) -> Option<Endpoint> {
    if !closed(value) || value.ends_with(['?', '~', '%']) {
        return None;
    }
    let bounds = AssertionTime::new(
        None,
        None,
        Some(value.into()),
        TimePrecision::Day,
        zone.clone(),
        false,
        None,
    )
    .ok()?
    .resolve(|_| None);
    let point = |bound| match bound {
        AssertionTimeBound::Known(point) | AssertionTimeBound::Uncertain(point) => Some(point),
        _ => None,
    };
    let lower = point(bounds.start())?;
    let upper = point(bounds.end())?;
    let upper = if is_timestamp(value) { lower } else { upper };
    Some(Endpoint { lower, upper })
}

fn difference(left: TimePoint, right: TimePoint) -> Option<i128> {
    match (left, right) {
        (TimePoint::Instant(left), TimePoint::Instant(right)) => left.checked_sub(right),
        (TimePoint::Civil(left), TimePoint::Civil(right)) => {
            let civil_nanos = |civil: brain_core::time::CivilDateTime| {
                let (year, month, day) = civil.date();
                let (hour, minute, second, nanos) = civil.clock();
                let date =
                    Date::from_calendar_date(year, Month::try_from(month).ok()?, day).ok()?;
                let time = Time::from_hms_nano(hour, minute, second, nanos).ok()?;
                Some(
                    PrimitiveDateTime::new(date, time)
                        .assume_utc()
                        .unix_timestamp_nanos(),
                )
            };
            civil_nanos(left)?.checked_sub(civil_nanos(right)?)
        }
        _ => None,
    }
}

fn created_offset(created_at: &CreatedAt) -> Option<ZoneOffset> {
    match (created_at.value(), created_at.zone()) {
        (_, Some(Zone::Offset(offset))) => Some(*offset),
        (TimePoint::Instant(_), None) => Some(ZoneOffset::UTC),
        _ => None,
    }
}

fn written_offset(value: &str) -> Option<ZoneOffset> {
    value.split('/').find_map(|bound| {
        let (_, clock) = bound.split_once('T')?;
        let clock = clock.trim_end_matches(['?', '~', '%']);
        let offset = if clock.ends_with('Z') {
            UtcOffset::UTC
        } else {
            let at = clock.find(['+', '-'])?;
            let zone = clock.get(at..)?;
            let (hours, minutes) = zone.get(1..)?.split_once(':')?;
            let sign = if zone.starts_with('-') { -1 } else { 1 };
            UtcOffset::from_hms(
                hours.parse::<i8>().ok()?.checked_mul(sign)?,
                minutes.parse::<i8>().ok()?.checked_mul(sign)?,
                0,
            )
            .ok()?
        };
        ZoneOffset::from_seconds(offset.whole_seconds()).ok()
    })
}
