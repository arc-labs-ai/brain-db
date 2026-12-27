use brain_core::nodes::assertion::MAX_SLOT_SPAN_BYTES;
use brain_core::nodes::assertion_derivation::{AdmissionDiagnosticKind, ComposeReason, FactField};
use brain_core::nodes::{
    names_calendar_point, weekday_from_reference, year_from_reference, AssertionTime,
    AssertionTimeBound, AssertionTimeError, CreatedAt, Modality, Recurrence, ReferenceTime,
    YearSide, Zone,
};
use brain_core::time::{RecurrenceRule, Span, TimePoint, TimePrecision, ZoneOffset};
use time::{Date, Month, PrimitiveDateTime, Time, UtcOffset};
use AdmissionDiagnosticKind::{
    TimeActualAfterCreatedAt, TimeDurationMismatch, TimeInvalidEdtf, TimeInvalidRecurrence,
    TimePrecisionMismatch, TimeRecurringPoint, TimeUnsplitRange, TimeYearFromReference,
};
use FactField::{Anchor, Precision};

/// A fact's time after validation against its quote, precision, durations and the source
/// reference time.
///
/// A time that fails validation never refuses the fact: it degrades to its cited text with
/// an unknown value, and a note names why. A date stated without a year takes its year from
/// the reference time when the fact's modality picks a side, and a day named only by its
/// weekday (`XXXX-WXX-D`) takes its date the same way.
///
/// A repeating time is never one of its occurrences. A fact that repeats keeps its RFC 5545
/// rule, or the rule its unplaced day names (`XXXX-WXX-1` → every Monday, `XXXX-03-03` →
/// every March 3rd), and no single calendar day: an unplaced day is never dated from the
/// reference time, and a calendar day given as its value is dropped. A time of day, a coarser
/// calendar unit and a period the repetition holds over stay.
pub struct FactTime {
    value: AssertionTime,
    notes: Vec<TimeNote>,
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

/// How a fact occurs: its modality, whether it repeats, and the RFC 5545 rule the composer
/// gave for its repetition.
pub struct Occurrence {
    modality: Modality,
    recurrence: Recurrence,
    rule: Option<Box<str>>,
}

impl Occurrence {
    #[must_use]
    pub const fn new(modality: Modality, recurrence: Recurrence, rule: Option<Box<str>>) -> Self {
        Self {
            modality,
            recurrence,
            rule,
        }
    }
}

/// The words a time cites in the source, and whether the source states it as
/// roughly that time, as the composer labels it in any language.
#[derive(Clone, Copy)]
pub struct TimeWording<'a> {
    quote: Option<(&'a str, Span)>,
    approximate: bool,
}

impl<'a> TimeWording<'a> {
    #[must_use]
    pub const fn new(quote: Option<(&'a str, Span)>, approximate: bool) -> Self {
        Self { quote, approximate }
    }
}

impl FactTime {
    /// Refuses only a time quote that cannot be stored as a citation.
    pub fn new(
        value: Option<Box<str>>,
        precision: Box<str>,
        anchor: Option<Box<str>>,
        wording: TimeWording<'_>,
        reference: Option<&ReferenceTime>,
        occurrence: Occurrence,
        durations: impl Iterator<Item = i128>,
    ) -> Result<Self, ComposeReason> {
        let Occurrence {
            modality,
            recurrence,
            rule,
        } = occurrence;
        let mut notes = Vec::new();
        let rule = match rule.filter(|rule| !rule.trim().is_empty()) {
            Some(rule) => {
                let parsed = RecurrenceRule::parse(&rule).ok();
                if parsed.is_none() {
                    notes.push(TimeNote::new(TimeInvalidRecurrence, FactField::Rule));
                }
                parsed
            }
            None => None,
        };
        let zone = value
            .as_deref()
            .and_then(written_offset)
            .or_else(|| reference.and_then(|reference| created_offset(reference.at())))
            .map_or(Zone::Floating, Zone::Offset);
        let mut positioned_by_reference = anchor.is_some();
        let repeats = rule.is_some() || recurrence == Recurrence::Recurring;
        let (value, precision, rule) = if repeats {
            let rule = rule.or_else(|| value.as_deref().and_then(RecurrenceRule::from_unspecified));
            match value {
                Some(value) if names_calendar_point(&value) => {
                    notes.push(TimeNote::new(TimeRecurringPoint, FactField::Value));
                    (None, Box::<str>::from("unknown"), rule)
                }
                value => (value, precision, rule),
            }
        } else {
            let value = match (value, reference, YearSide::for_modality(modality)) {
                (Some(value), Some(reference), Some(side)) => {
                    let at = reference.at();
                    // A day named by its weekday alone takes its date from the reference by
                    // the fact's modality, like a date stated without a year.
                    if let Some(day) =
                        weekday_from_reference(&value, at.value(), created_offset(at), side)
                    {
                        positioned_by_reference = true;
                        Some(day)
                    } else {
                        match year_from_reference(&value, at.value(), created_offset(at), side) {
                            Some(dated) => {
                                positioned_by_reference = true;
                                notes.push(TimeNote::new(TimeYearFromReference, FactField::Value));
                                Some(dated)
                            }
                            None => Some(value),
                        }
                    }
                }
                (value, _, _) => value,
            };
            (value, precision, None)
        };
        let checked = checked(
            value,
            &precision,
            anchor.as_deref(),
            wording,
            &zone,
            reference.map(ReferenceTime::at),
            modality,
            rule.is_some(),
            durations,
        );
        match checked {
            Ok(time) => {
                let explained = time
                    .with_explanation(
                        precision,
                        anchor,
                        reference
                            .filter(|_| positioned_by_reference)
                            .map(ReferenceTime::basis),
                    )
                    .and_then(|time| match rule.clone() {
                        Some(rule) => time.with_rule(rule),
                        None => Ok(time),
                    });
                match explained {
                    Ok(value) => Ok(Self { value, notes }),
                    Err(_) => degraded(
                        wording,
                        zone,
                        anchor_explanation(None),
                        rule,
                        notes,
                        TimeNote::new(TimePrecisionMismatch, Precision),
                    ),
                }
            }
            Err(Fault::Citation) => Err(ComposeReason::MalformedCitation),
            Err(Fault::Time(kind, field)) => degraded(
                wording,
                zone,
                anchor_explanation(anchor),
                rule,
                notes,
                TimeNote::new(kind, field),
            ),
        }
    }

    pub fn into_parts(self) -> (AssertionTime, Vec<TimeNote>) {
        (self.value, self.notes)
    }
}

enum Fault {
    Citation,
    Time(AdmissionDiagnosticKind, FactField),
}

/// The fact time as cited text with an unknown value, its repetition rule when it repeats,
/// and the model's explanation. A year taken from the reference time is no longer part of
/// the time, so its note is dropped.
fn degraded(
    wording: TimeWording<'_>,
    zone: Zone,
    anchor: Option<Box<str>>,
    rule: Option<RecurrenceRule>,
    mut notes: Vec<TimeNote>,
    note: TimeNote,
) -> Result<FactTime, ComposeReason> {
    let TimeWording { quote, approximate } = wording;
    let value = AssertionTime::new(
        quote.map(|(text, _)| text.into()),
        quote.map(|(_, span)| span),
        None,
        TimePrecision::Unknown,
        zone,
        approximate,
        None,
    )
    .and_then(|time| time.with_explanation("unknown".into(), anchor, None))
    .and_then(|time| match rule {
        Some(rule) => time.with_rule(rule),
        None => Ok(time),
    })
    .map_err(|_| ComposeReason::MalformedCitation)?;
    notes.retain(|kept| kept.kind != TimeYearFromReference);
    notes.push(note);
    Ok(FactTime { value, notes })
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
    wording: TimeWording<'_>,
    zone: &Zone,
    reference: Option<&CreatedAt>,
    modality: Modality,
    repeats_by_rule: bool,
    durations: impl Iterator<Item = i128>,
) -> Result<AssertionTime, Fault> {
    let interval = value.as_deref().and_then(|value| value.split_once('/'));
    let bounding = precision == "unknown_within_range";
    let mismatch = |field| Fault::Time(TimePrecisionMismatch, field);
    if precision.trim().is_empty() {
        return Err(mismatch(Precision));
    }
    // protocol-token: time precision of Brain's compose output schema
    if value.is_none() && !repeats_by_rule && precision != "unknown" {
        return Err(mismatch(Precision));
    }
    if value.is_none() && !repeats_by_rule && anchor.is_none_or(|s| s.trim().is_empty()) {
        return Err(mismatch(Anchor));
    }
    if bounding && !interval.is_some_and(|(first, last)| closed(first) && closed(last)) {
        return Err(mismatch(FactField::Value));
    }
    let granularity = match precision {
        // A repeating time without a value names no calendar unit of its own.
        _ if value.is_none() => TimePrecision::Unknown,
        // protocol-token: time precision of Brain's compose output schema
        "unknown" => TimePrecision::Unknown,
        "unknown_within_range" => TimePrecision::UnknownWithinRange,
        // protocol-token: time precision of Brain's compose output schema
        "year" => TimePrecision::Year,
        // protocol-token: time precision of Brain's compose output schema
        "season" => TimePrecision::Season,
        // protocol-token: time precision of Brain's compose output schema
        "month" => TimePrecision::Month,
        // protocol-token: time precision of Brain's compose output schema
        "week" => TimePrecision::Week,
        // protocol-token: time precision of Brain's compose output schema
        "day" => TimePrecision::Day,
        "part_of_day" => TimePrecision::PartOfDay,
        // protocol-token: time precision of Brain's compose output schema
        "hour" => TimePrecision::Hour,
        // protocol-token: time precision of Brain's compose output schema
        "minute" => TimePrecision::Minute,
        // protocol-token: time precision of Brain's compose output schema
        "second" => TimePrecision::Second,
        "nanosecond" | "nanos" => TimePrecision::Nanos,
        _ => endpoint_precision(value.as_deref().unwrap_or_default()),
    };
    let TimeWording { quote, approximate } = wording;
    let time = AssertionTime::new(
        quote.map(|(text, _)| text.into()),
        quote.map(|(_, span)| span),
        value.clone(),
        granularity,
        zone.clone(),
        approximate,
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
            // Whole days count either inclusively ("June 22–26" is five
            // days) or as elapsed time ("within 3 days" of June 1 ends June
            // 4); a duration matching either count agrees with the interval.
            let observed = if start.is_some_and(is_day) && end.is_some_and(is_day) {
                difference(last.lower, first.lower).map(|elapsed| [elapsed, elapsed + DAY])
            } else if start.is_some_and(is_timestamp) && end.is_some_and(is_timestamp) {
                difference(last.lower, first.lower).map(|elapsed| [elapsed, elapsed])
            } else {
                None
            };
            let mut durations = durations;
            if let (Some(observed), Some(expected)) = (observed, durations.next()) {
                if durations.all(|other| other == expected) && !observed.contains(&expected) {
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
