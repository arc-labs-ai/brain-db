use std::cmp::Ordering;

use serde::{Deserialize, Serialize};

use crate::nodes::assertion::MAX_SLOT_SPAN_BYTES;
use crate::nodes::assertion_derivation::AssertionId;
use crate::time::{
    CivilDateTime, RecurrenceRule, Span, SpanError, TimePoint, TimePrecision, ZoneOffset,
};

use super::{
    AnchorOffset, AnchorRelation, AssertionTime, TimeAnchor, TimeBasis, TimeExplanation,
    TimeExplanationRef, Zone,
};
use crate::nodes::{ReferenceBasis, ReferenceTime};

const SECOND: i128 = 1_000_000_000;
const MINUTE: i128 = 60 * SECOND;
const HOUR: i128 = 60 * MINUTE;
const DAY: i128 = 24 * HOUR;
/// A leap year, against which a yearless month and day is checked.
const LEAP_YEAR: i32 = 2000;
const UNRESOLVED: AssertionTimeBounds = AssertionTimeBounds {
    start: AssertionTimeBound::Unresolved,
    end: AssertionTimeBound::Unresolved,
};

#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
pub enum AssertionTimeError {
    #[error("time text must be nonempty and fit the slot text limit")]
    Text,
    #[error("time citation exceeds the slot span limit or differs from the supplied text")]
    CitationText,
    #[error("invalid time citation")]
    Citation(#[from] SpanError),
    #[error("fact time precision label or anchor explanation is invalid")]
    Explanation,
    #[error("invalid EDTF level 1 time value")]
    Value,
    #[error("time bounds must be ordered on the same time basis")]
    Bounds,
    #[error("invalid time zone identifier or conflicting offset")]
    Zone,
    #[error("invalid or empty ISO 8601 anchor duration")]
    Offset,
    #[error("a repeating time names no single calendar date")]
    RecurringPoint,
    #[error("invalid RFC 5545 recurrence rule")]
    Rule,
}

/// An inclusive lower or exclusive upper time bound, with its known status.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AssertionTimeBound {
    Known(TimePoint),
    Uncertain(TimePoint),
    Open,
    Unknown,
    Unresolved,
}

impl AssertionTimeBound {
    fn map_point(self, map: impl FnOnce(TimePoint) -> Option<TimePoint>) -> Self {
        match self {
            Self::Known(point) => map(point).map_or(Self::Unresolved, Self::Known),
            Self::Uncertain(point) => map(point).map_or(Self::Unresolved, Self::Uncertain),
            Self::Open => Self::Unresolved,
            bound => bound,
        }
    }

    fn point(self) -> Option<TimePoint> {
        match self {
            Self::Known(point) | Self::Uncertain(point) => Some(point),
            Self::Open | Self::Unknown | Self::Unresolved => None,
        }
    }

    fn require_point(self) -> Self {
        self.map_point(Some)
    }
}

/// A state hold interval or an event containing interval.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "TimeBoundsFields")]
pub struct AssertionTimeBounds {
    start: AssertionTimeBound,
    end: AssertionTimeBound,
}

#[derive(Deserialize)]
struct TimeBoundsFields {
    start: AssertionTimeBound,
    end: AssertionTimeBound,
}

impl TryFrom<TimeBoundsFields> for AssertionTimeBounds {
    type Error = AssertionTimeError;

    fn try_from(fields: TimeBoundsFields) -> Result<Self, Self::Error> {
        Self::new(fields.start, fields.end)
    }
}

impl AssertionTimeBounds {
    pub fn new(
        start: AssertionTimeBound,
        end: AssertionTimeBound,
    ) -> Result<Self, AssertionTimeError> {
        if let (Some(start), Some(end)) = (start.point(), end.point()) {
            if compare_points(start, end) != Some(Ordering::Less) {
                return Err(AssertionTimeError::Bounds);
            }
        }
        Ok(Self { start, end })
    }

    #[must_use]
    pub const fn start(self) -> AssertionTimeBound {
        self.start
    }

    #[must_use]
    pub const fn end(self) -> AssertionTimeBound {
        self.end
    }
}

impl AssertionTime {
    pub fn new(
        text: Option<Box<str>>,
        span: Option<Span>,
        value: Option<Box<str>>,
        precision: TimePrecision,
        zone: Zone,
        approximate: bool,
        anchor: Option<TimeAnchor>,
    ) -> Result<Self, AssertionTimeError> {
        if text
            .as_ref()
            .is_some_and(|text| text.len() > MAX_SLOT_SPAN_BYTES || text.trim().is_empty())
        {
            return Err(AssertionTimeError::Text);
        }
        if let Some(span) = span {
            let len = (span.end() - span.start()) as usize;
            if len > MAX_SLOT_SPAN_BYTES || text.as_ref().is_some_and(|text| text.len() != len) {
                return Err(AssertionTimeError::CitationText);
            }
        }
        if matches!(&zone, Zone::Iana(name) if !iana_zone_name(name)) {
            return Err(AssertionTimeError::Zone);
        }
        let mut qualified = false;
        if let Some(value) = &value {
            let value = parse_value(value)?;
            value.bounds(&zone)?;
            qualified = value.approximate();
        }
        Ok(Self {
            text,
            span,
            value,
            precision,
            zone,
            approximate: approximate || qualified,
            anchor,
            explanation: None,
            rule: None,
            basis: TimeBasis::Stated,
        })
    }

    /// The memory's own time standing in for a fact that states no time: the
    /// calendar day of `reference` (a civil time's own date, an instant's UTC
    /// date), cited nowhere, explained against the reference's clock.
    ///
    /// - Clinical note "Patient reports dizziness", said at 2026-04-02T09:00 →
    ///   `value=2026-04-02, precision=day, basis=memory_time`.
    pub fn memory_time(reference: &ReferenceTime) -> Result<Self, AssertionTimeError> {
        let (year, month, day) = match reference.at().value() {
            TimePoint::Civil(at) => at.date(),
            TimePoint::Instant(nanos) => civil_from_nanos(nanos)
                .ok_or(AssertionTimeError::Value)?
                .date(),
        };
        let mut time = Self::new(
            None,
            None,
            Some(format!("{year:04}-{month:02}-{day:02}").into()),
            TimePrecision::Day,
            Zone::Floating,
            false,
            None,
        )?;
        time.explanation = Some(TimeExplanation {
            precision: "day".into(), // protocol-token: compose time precision marker
            anchor: None,
            reference: Some(reference.basis()),
        });
        time.basis = TimeBasis::MemoryTime;
        Ok(time)
    }

    /// Whether the fact states no time of its own: no words for it, no
    /// value, no repetition and no relation to another fact's time. Time
    /// words that resolve to no value are still the fact's stated time.
    #[must_use]
    pub fn states_no_time(&self) -> bool {
        self.text.is_none() && self.value.is_none() && self.rule.is_none() && self.anchor.is_none()
    }

    /// Which of the two times this is.
    #[must_use]
    pub const fn basis(&self) -> TimeBasis {
        self.basis
    }

    /// This time with `basis` recorded, as a stored time is read back.
    #[must_use]
    pub const fn with_basis(mut self, basis: TimeBasis) -> Self {
        self.basis = basis;
        self
    }

    /// The time repeating by `rule`. Refuses a value naming one calendar date
    /// or date and time: a repeating time keeps an empty value, a time of day
    /// (`T09:30`) or the period the rule holds over (`2026-12-01/..`).
    pub fn with_rule(mut self, rule: RecurrenceRule) -> Result<Self, AssertionTimeError> {
        if self.value.as_deref().is_some_and(names_calendar_point) {
            return Err(AssertionTimeError::RecurringPoint);
        }
        self.rule = Some(rule);
        Ok(self)
    }

    /// How the time repeats, when it repeats.
    #[must_use]
    pub const fn rule(&self) -> Option<&RecurrenceRule> {
        self.rule.as_ref()
    }

    pub fn with_explanation(
        mut self,
        precision: Box<str>,
        anchor: Option<Box<str>>,
        reference: Option<ReferenceBasis>,
    ) -> Result<Self, AssertionTimeError> {
        if precision.trim().is_empty()
            || precision.len() > MAX_SLOT_SPAN_BYTES
            || anchor
                .as_ref()
                .is_some_and(|anchor| anchor.len() > MAX_SLOT_SPAN_BYTES)
        {
            return Err(AssertionTimeError::Explanation);
        }
        self.explanation = Some(super::TimeExplanation {
            precision,
            anchor,
            reference,
        });
        Ok(self)
    }

    #[must_use]
    pub fn explanation(&self) -> Option<TimeExplanationRef<'_>> {
        self.explanation.as_ref().map(|value| TimeExplanationRef {
            precision: value.precision.as_ref(),
            anchor: value.anchor.as_deref(),
            reference: value.reference,
        })
    }

    pub fn validate_for_text(&self, memory_text: &str) -> Result<(), AssertionTimeError> {
        if let Some(span) = self.span {
            let cited = span.slice(memory_text)?;
            if self.text.as_deref().is_some_and(|text| text != cited) {
                return Err(AssertionTimeError::CitationText);
            }
        }
        Ok(())
    }

    #[must_use]
    pub fn resolve(
        &self,
        anchor_interval: impl FnOnce(AssertionId) -> Option<AssertionTimeBounds>,
    ) -> AssertionTimeBounds {
        if let Some(value) = self.value.as_deref() {
            return DateValue::parse(value)
                .and_then(|value| value.bounds(&self.zone).ok())
                .unwrap_or(UNRESOLVED);
        }
        let Some(anchor) = &self.anchor else {
            return UNRESOLVED;
        };
        let Some(interval) = anchor_interval(anchor.target) else {
            return UNRESOLVED;
        };
        anchor.resolve_interval(interval, self.precision, &self.zone)
    }

    /// The end of the calendar unit the value's start names: the end of the
    /// stated day for "since Monday" (`2026-12-14/..`), of the stated month
    /// for "from March" (`2027-03/..`). Unresolved for a time of day, an
    /// unplaced date and a value without a dated start.
    #[must_use]
    pub fn start_unit_end(&self) -> AssertionTimeBound {
        let Some(value) = self.value.as_deref() else {
            return AssertionTimeBound::Unresolved;
        };
        let start = value.split_once('/').map_or(value, |(start, _)| start);
        match DateBound::parse(start) {
            Some(DateBound::Date(date)) => date
                .bound(&self.zone, true)
                .unwrap_or(AssertionTimeBound::Unresolved),
            _ => AssertionTimeBound::Unresolved,
        }
    }

    /// The start of the calendar unit the value's end names: the start of the
    /// stated last day for "since Monday" resolved through the day of writing
    /// (`2026-12-14/2026-12-17` → 2026-12-17). Unresolved for an open or
    /// unknown end, a time of day, an unplaced date and a value without a
    /// dated end.
    #[must_use]
    pub fn end_unit_start(&self) -> AssertionTimeBound {
        let Some((_, end)) = self
            .value
            .as_deref()
            .and_then(|value| value.split_once('/'))
        else {
            return AssertionTimeBound::Unresolved;
        };
        match DateBound::parse(end) {
            Some(DateBound::Date(date)) => date
                .bound(&self.zone, false)
                .unwrap_or(AssertionTimeBound::Unresolved),
            _ => AssertionTimeBound::Unresolved,
        }
    }

    /// Whether the expression states when the period it dates ends, rather
    /// than only placing the fact within a calendar period. A state dated by
    /// a period alone ("as of today", "in March") holds from that period on;
    /// only a stated end closes it.
    ///
    /// - Chat "As of today I live in Lisbon" → `2026-12-16`: no end.
    /// - Contract "The lease runs from 2024-01-01 to 2024-12-31" →
    ///   `2024-01-01/2024-12-31`: ends.
    /// - Clinical note "On warfarin until surgery" → anchor `until`: ends.
    /// - Ticket "Read-only since the migration" → anchor `after`: no end.
    #[must_use]
    pub fn states_end(&self) -> bool {
        if let Some(value) = self.value.as_deref() {
            return matches!(
                DateValue::parse(value),
                Some(DateValue::Interval(_, DateBound::Date(_)))
            );
        }
        self.anchor
            .as_ref()
            .is_some_and(|anchor| match anchor.relation {
                AnchorRelation::Until | AnchorRelation::Ends => true,
                AnchorRelation::Before | AnchorRelation::During => anchor.offset.is_none(),
                AnchorRelation::After | AnchorRelation::Starts => false,
            })
    }

    #[must_use]
    pub fn text(&self) -> Option<&str> {
        self.text.as_deref()
    }

    #[must_use]
    pub const fn span(&self) -> Option<Span> {
        self.span
    }

    #[must_use]
    pub fn value(&self) -> Option<&str> {
        self.value.as_deref()
    }

    #[must_use]
    pub const fn precision(&self) -> TimePrecision {
        self.precision
    }

    #[must_use]
    pub const fn zone(&self) -> &Zone {
        &self.zone
    }

    #[must_use]
    pub const fn approximate(&self) -> bool {
        self.approximate
    }

    #[must_use]
    pub const fn anchor(&self) -> Option<&TimeAnchor> {
        self.anchor.as_ref()
    }
}

impl TimeAnchor {
    pub fn new(
        target: AssertionId,
        relation: AnchorRelation,
        offset: Option<AnchorOffset>,
    ) -> Result<Self, AssertionTimeError> {
        if let Some(offset) = &offset {
            let (duration, limit) = parse_duration(offset).ok_or(AssertionTimeError::Offset)?;
            if limit && duration == Duration::nanos(0) {
                return Err(AssertionTimeError::Offset);
            }
        }
        Ok(Self {
            target,
            relation,
            offset,
        })
    }

    #[must_use]
    pub const fn target(&self) -> AssertionId {
        self.target
    }

    #[must_use]
    pub const fn relation(&self) -> AnchorRelation {
        self.relation
    }

    #[must_use]
    pub const fn offset(&self) -> Option<&AnchorOffset> {
        self.offset.as_ref()
    }

    fn resolve_interval(
        &self,
        interval: AssertionTimeBounds,
        precision: TimePrecision,
        zone: &Zone,
    ) -> AssertionTimeBounds {
        use AnchorRelation::{After, Before, During, Ends, Starts, Until};
        use AssertionTimeBound::{Open, Unresolved};

        let (start, end) = (interval.start.require_point(), interval.end.require_point());
        let Some((duration, at_most)) = self.offset.as_ref().and_then(parse_duration) else {
            return match self.relation {
                Before | Until => AssertionTimeBounds {
                    start: Open,
                    end: start,
                },
                After => AssertionTimeBounds {
                    start: end,
                    end: Open,
                },
                During => interval,
                Starts => AssertionTimeBounds {
                    start,
                    end: Unresolved,
                },
                Ends => AssertionTimeBounds {
                    start: Unresolved,
                    end,
                },
            };
        };
        let offset = fixed_zone(zone);
        let shift = |bound: AssertionTimeBound, direction| {
            bound.map_point(|point| duration.shift(point, direction, offset))
        };
        let bucket = |bound: AssertionTimeBound| {
            bound.map_point(|point| precision_width(precision)?.shift(point, 1, offset))
        };
        let (lower, upper) = match self.relation {
            Before => {
                let lower = shift(start, -1);
                let upper = if at_most {
                    start
                } else {
                    limit_end(bucket(lower), start)
                };
                (lower, upper)
            }
            After => {
                let displaced = shift(end, 1);
                if at_most {
                    (end, displaced)
                } else {
                    (displaced, bucket(displaced))
                }
            }
            During => {
                let displaced = shift(start, 1);
                let (lower, upper) = if at_most {
                    (start, displaced)
                } else {
                    (displaced, bucket(displaced))
                };
                (lower, limit_end(upper, interval.end))
            }
            Starts => {
                let upper = shift(start, 1);
                (start, limit_end(upper, interval.end))
            }
            Ends => {
                let lower = shift(end, -1);
                (limit_start(lower, interval.start), end)
            }
            Until => (shift(start, -1), start),
        };
        AssertionTimeBounds::new(lower, upper).unwrap_or(UNRESOLVED)
    }
}

fn parse_duration(offset: &AnchorOffset) -> Option<(Duration, bool)> {
    let (value, at_most) = match offset {
        AnchorOffset::Exact(value) => (value, false),
        AnchorOffset::AtMost(value) => (value, true),
    };
    if value.len() > MAX_SLOT_SPAN_BYTES {
        return None;
    }
    Some((Duration::from_iso(value)?, at_most))
}

fn precision_width(precision: TimePrecision) -> Option<Duration> {
    Some(match precision {
        TimePrecision::Year => Duration::months(12),
        TimePrecision::Season => Duration::months(3),
        TimePrecision::Month => Duration::months(1),
        TimePrecision::Week => Duration::nanos(7 * DAY),
        TimePrecision::Day => Duration::nanos(DAY),
        TimePrecision::Hour => Duration::nanos(HOUR),
        TimePrecision::Minute => Duration::nanos(MINUTE),
        TimePrecision::Second => Duration::nanos(SECOND),
        TimePrecision::Nanos => Duration::nanos(1),
        TimePrecision::PartOfDay | TimePrecision::Unknown | TimePrecision::UnknownWithinRange => {
            return None
        }
    })
}

fn limit_end(bound: AssertionTimeBound, limit: AssertionTimeBound) -> AssertionTimeBound {
    limit_bound(bound, limit, Ordering::Greater)
}

fn limit_start(bound: AssertionTimeBound, limit: AssertionTimeBound) -> AssertionTimeBound {
    limit_bound(bound, limit, Ordering::Less)
}

fn limit_bound(
    bound: AssertionTimeBound,
    limit: AssertionTimeBound,
    exceeds: Ordering,
) -> AssertionTimeBound {
    use AssertionTimeBound::{Open, Uncertain, Unresolved};

    if limit == Open || bound.point().is_none() {
        return bound;
    }
    let Some(limit_point) = limit.point() else {
        return limit;
    };
    let Some(point) = bound.point() else {
        return bound;
    };
    let Some(order) = compare_points(point, limit_point) else {
        return Unresolved;
    };
    let clipped = if order == exceeds { limit_point } else { point };
    if matches!(bound, Uncertain(_)) || matches!(limit, Uncertain(_)) {
        Uncertain(clipped)
    } else {
        AssertionTimeBound::Known(clipped)
    }
}

fn fixed_zone(zone: &Zone) -> Option<ZoneOffset> {
    match zone {
        Zone::Offset(offset) => Some(*offset),
        Zone::Floating | Zone::Iana(_) => None,
    }
}

/// Whether `value` is a time this layer reads: an EDTF date, date and time,
/// month, year or period, or an ISO 8601 time of day.
#[must_use]
pub fn is_time_value(value: &str) -> bool {
    parse_value(value).is_ok()
}

fn parse_value(value: &str) -> Result<DateValue, AssertionTimeError> {
    if value.len() > MAX_SLOT_SPAN_BYTES {
        return Err(AssertionTimeError::Value);
    }
    DateValue::parse(value).ok_or(AssertionTimeError::Value)
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Duration {
    months: i64,
    nanos: i128,
}

impl Duration {
    const fn months(months: i64) -> Self {
        Self { months, nanos: 0 }
    }

    const fn nanos(nanos: i128) -> Self {
        Self { months: 0, nanos }
    }

    fn from_iso(value: &str) -> Option<Self> {
        let mut input = value.strip_prefix('P')?.as_bytes();
        let mut duration = Self::nanos(0);
        let mut previous = 0;
        let mut clock = false;
        let mut has_component = false;
        while !input.is_empty() {
            if let Some(rest) = input.strip_prefix(b"T") {
                if clock || rest.is_empty() {
                    return None;
                }
                clock = true;
                input = rest;
            }
            let unit_at = input.iter().position(u8::is_ascii_alphabetic)?;
            let unit = input[unit_at];
            let number = std::str::from_utf8(&input[..unit_at]).ok()?;
            input = &input[unit_at + 1..];

            let (order, months, nanos) = match (clock, unit) {
                (false, b'Y') => (1, 12, 0),
                (false, b'M') => (2, 1, 0),
                (false, b'W') if previous == 0 && input.is_empty() => (3, 0, 7 * DAY),
                (false, b'D') => (4, 0, DAY),
                (true, b'H') => (5, 0, HOUR),
                (true, b'M') => (6, 0, MINUTE),
                (true, b'S') => (7, 0, SECOND),
                _ => return None,
            };
            if order <= previous {
                return None;
            }
            previous = order;
            has_component = true;

            let (whole, fraction) = match number.split_once(['.', ',']) {
                Some((whole, fraction)) if input.is_empty() && months == 0 => {
                    (whole, fraction_units(fraction, nanos)?)
                }
                Some(_) => return None,
                None => (number, 0),
            };
            let whole = whole.parse::<u32>().ok().filter(|_| digits(whole))?;
            duration.months += i64::from(whole) * months;
            duration.nanos += i128::from(whole) * nanos + fraction;
        }
        has_component.then_some(duration)
    }

    fn shift(
        self,
        point: TimePoint,
        direction: i64,
        zone: Option<ZoneOffset>,
    ) -> Option<TimePoint> {
        let nanos = i128::from(direction) * self.nanos;
        let months = direction * self.months;
        match point {
            TimePoint::Civil(civil) => {
                let shifted = shift_months(civil, months)?;
                civil_from_nanos(civil_nanos(shifted).checked_add(nanos)?).map(TimePoint::Civil)
            }
            TimePoint::Instant(instant) => {
                let calendar_shifted = if months == 0 {
                    instant
                } else {
                    let offset = i128::from(zone?.seconds_east()) * SECOND;
                    let local = civil_from_nanos(instant.checked_add(offset)?)?;
                    civil_nanos(shift_months(local, months)?).checked_sub(offset)?
                };
                packable_instant(calendar_shifted.checked_add(nanos)?)
            }
        }
    }
}

fn iana_zone_name(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 255
        && value.split('/').all(|part| {
            let mut bytes = part.bytes();
            !matches!(part, "." | "..")
                && bytes
                    .next()
                    .is_some_and(|byte| byte.is_ascii_alphabetic() || matches!(byte, b'.' | b'_'))
                && bytes.all(|byte| {
                    byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-' | b'+')
                })
        })
}

fn digits(value: &str) -> bool {
    !value.is_empty() && value.bytes().all(|byte| byte.is_ascii_digit())
}

fn fraction_units(value: &str, unit: i128) -> Option<i128> {
    if !digits(value) || value.len() > 9 {
        return None;
    }
    let divisor = 10_i128.pow(value.len() as u32);
    Some(value.parse::<i128>().ok()? * unit / divisor)
}

fn fixed_digits(value: &str, len: usize) -> Option<u8> {
    (value.len() == len && digits(value))
        .then(|| value.parse().ok())
        .flatten()
}

#[derive(Clone, Copy)]
struct CalendarPeriod {
    start: CivilDateTime,
    width: Duration,
    offset: Option<ZoneOffset>,
}

/// A written UTC offset must agree with the time's zone evidence.
fn check_embedded_offset(
    embedded: Option<ZoneOffset>,
    zone: &Zone,
) -> Result<(), AssertionTimeError> {
    match (embedded, zone) {
        (None, _) | (Some(_), Zone::Iana(_)) => Ok(()),
        (Some(embedded), Zone::Offset(offset)) if *offset == embedded => Ok(()),
        (Some(_), Zone::Offset(_) | Zone::Floating) => Err(AssertionTimeError::Zone),
    }
}

impl CalendarPeriod {
    fn bound(self, zone: &Zone, upper: bool) -> Result<Option<TimePoint>, AssertionTimeError> {
        check_embedded_offset(self.offset, zone)?;
        let start = TimePoint::Civil(self.start);
        let point = if upper {
            self.width.shift(start, 1, None)
        } else {
            Some(start)
        };
        let offset = self.offset.or_else(|| fixed_zone(zone));
        Ok(point.and_then(|point| {
            if let (TimePoint::Civil(civil), Some(offset)) = (point, offset) {
                packable_instant(civil_nanos(civil) - i128::from(offset.seconds_east()) * SECOND)
            } else {
                Some(point)
            }
        }))
    }
}

enum DateBound {
    Date(ParsedDate),
    Open,
    Unknown,
}

impl DateBound {
    fn parse(value: &str) -> Option<Self> {
        match value {
            ".." => Some(Self::Open),
            "" => Some(Self::Unknown),
            value => ParsedDate::parse(value).map(Self::Date),
        }
    }

    fn bound(&self, zone: &Zone, upper: bool) -> Result<AssertionTimeBound, AssertionTimeError> {
        match self {
            Self::Open => Ok(AssertionTimeBound::Open),
            Self::Unknown => Ok(AssertionTimeBound::Unknown),
            Self::Date(date) => date.bound(zone, upper),
        }
    }

    fn approximate(&self) -> bool {
        matches!(self, Self::Date(date) if date.approximate)
    }
}

enum DateValue {
    Date(ParsedDate),
    Interval(DateBound, DateBound),
}

impl DateValue {
    fn parse(value: &str) -> Option<Self> {
        match value.split_once('/') {
            Some((start, end)) => {
                let start = DateBound::parse(start)?;
                let end = DateBound::parse(end)?;
                if !matches!(start, DateBound::Date(_)) && !matches!(end, DateBound::Date(_)) {
                    return None;
                }
                Some(Self::Interval(start, end))
            }
            None => ParsedDate::parse(value).map(Self::Date),
        }
    }

    fn bounds(&self, zone: &Zone) -> Result<AssertionTimeBounds, AssertionTimeError> {
        let (start, end) = match self {
            Self::Date(date) => (date.bound(zone, false)?, date.bound(zone, true)?),
            Self::Interval(start, end) => (start.bound(zone, false)?, end.bound(zone, true)?),
        };
        AssertionTimeBounds::new(start, end)
    }

    fn approximate(&self) -> bool {
        match self {
            Self::Date(date) => date.approximate,
            Self::Interval(start, end) => start.approximate() || end.approximate(),
        }
    }
}

/// Where a parsed value sits on the timeline.
#[derive(Clone, Copy)]
enum Placement {
    /// A calendar period: a date, a date and clock time, a month or a year.
    Period(CalendarPeriod),
    /// A clock time stated without a date (ISO 8601 `Thh:mm[:ss[.f]]`, with an
    /// optional UTC designator or offset). It names a time of day, which has
    /// no single position on the timeline, so its bounds stay unresolved.
    /// - Chat "Our standup is at 9:30" → `T09:30`, precision minute.
    /// - System event "The backup runs daily at 02:00 UTC" → `T02:00Z`.
    TimeOfDay(Option<ZoneOffset>),
    /// A date whose year is not stated.
    Unplaced,
}

#[derive(Clone, Copy)]
struct ParsedDate {
    placement: Placement,
    uncertain: bool,
    approximate: bool,
}

impl ParsedDate {
    fn bound(self, zone: &Zone, upper: bool) -> Result<AssertionTimeBound, AssertionTimeError> {
        use AssertionTimeBound::{Known, Uncertain, Unresolved};

        let period = match self.placement {
            Placement::Period(period) => period,
            Placement::TimeOfDay(offset) => {
                check_embedded_offset(offset, zone)?;
                return Ok(Unresolved);
            }
            Placement::Unplaced => return Ok(Unresolved),
        };
        Ok(match period.bound(zone, upper)? {
            Some(point) if self.uncertain => Uncertain(point),
            Some(point) => Known(point),
            None => Unresolved,
        })
    }

    fn parse(value: &str) -> Option<Self> {
        let (value, uncertain, approximate) = match value.as_bytes().last() {
            Some(b'?') => (value.strip_suffix('?')?, true, false),
            Some(b'~') => (value.strip_suffix('~')?, false, true),
            Some(b'%') => (value.strip_suffix('%')?, true, true),
            _ => (value, false, false),
        };
        if let Some(clock) = value.strip_prefix('T') {
            let clock = parse_clock(clock)?;
            CivilDateTime::new(
                2000,
                1,
                1,
                clock.hour,
                clock.minute,
                clock.second,
                clock.fraction,
            )
            .ok()?;
            return Some(Self {
                placement: Placement::TimeOfDay(clock.offset),
                uncertain,
                approximate,
            });
        }
        let (period, unspecified) = if let Some((date, clock)) = value.split_once('T') {
            let date = DateComponents::parse(date)?;
            if date.width != Some(Duration::nanos(DAY)) {
                return None;
            }
            let clock = parse_clock(clock)?;
            let Some(year) = date.year else {
                CivilDateTime::new(
                    LEAP_YEAR,
                    date.month,
                    date.day,
                    clock.hour,
                    clock.minute,
                    clock.second,
                    clock.fraction,
                )
                .ok()?;
                return Some(Self {
                    placement: Placement::Unplaced,
                    uncertain: true,
                    approximate,
                });
            };
            if date.unspecified {
                return None;
            }
            let start = CivilDateTime::new(
                year,
                date.month,
                date.day,
                clock.hour,
                clock.minute,
                clock.second,
                clock.fraction,
            )
            .ok()?;
            (
                Some(CalendarPeriod {
                    start,
                    width: clock.width,
                    offset: clock.offset,
                }),
                false,
            )
        } else {
            let date = DateComponents::parse(value)?;
            let period = match (date.year, date.width) {
                (Some(year), Some(width)) => Some(CalendarPeriod {
                    start: CivilDateTime::new(year, date.month, date.day, 0, 0, 0, 0).ok()?,
                    width,
                    offset: None,
                }),
                _ => None,
            };
            (period, date.unspecified)
        };
        Some(Self {
            placement: period.map_or(Placement::Unplaced, Placement::Period),
            uncertain: uncertain || unspecified,
            approximate,
        })
    }
}

struct DateComponents {
    year: Option<i32>,
    month: u8,
    day: u8,
    width: Option<Duration>,
    unspecified: bool,
}

impl DateComponents {
    fn parse(date: &str) -> Option<Self> {
        if let Some(year) = date.strip_prefix('Y') {
            let magnitude = year.strip_prefix('-').unwrap_or(year);
            if magnitude.len() < 5 || magnitude.starts_with('0') || !digits(magnitude) {
                return None;
            }
            return Some(Self {
                year: year.parse().ok(),
                month: 1,
                day: 1,
                width: Some(Duration::months(12)),
                unspecified: false,
            });
        }

        let (sign, date) = date.strip_prefix('-').map_or((1, date), |date| (-1, date));
        let mut fields = date.split('-');
        let year = fields.next()?;
        let month = fields.next();
        let day = fields.next();
        if year.len() != 4 || fields.next().is_some() {
            return None;
        }
        // protocol-token: ISO 8601 / TIMEX3 unknown-year placeholder
        if year == "XXXX" {
            return (sign > 0).then(|| Self::yearless(month?, day)).flatten();
        }

        let year_digits = year.trim_end_matches('X');
        if !digits(year_digits) || year_digits.len() < 2 {
            return None;
        }
        let unspecified = year_digits.len() != 4;
        if unspecified && month.is_some() {
            return None;
        }
        let years = 10_i32.pow((4 - year_digits.len()) as u32);
        let year =
            sign * year_digits.parse::<i32>().ok()? * years - if sign < 0 { years - 1 } else { 0 };
        let (month, day, width, unspecified) = match (month, day) {
            (None, None) => (
                1,
                1,
                Some(Duration::months(12 * i64::from(years))),
                unspecified,
            ),
            (Some("XX"), None | Some("XX")) => (1, 1, Some(Duration::months(12)), true),
            (Some(month), day) => {
                let month = fixed_digits(month, 2)?;
                match (month, day) {
                    (21..=24, None) => (month, 1, None, false),
                    (1..=12, None) => (month, 1, Some(Duration::months(1)), false),
                    (1..=12, Some("XX")) => (month, 1, Some(Duration::months(1)), true),
                    (1..=12, Some(day)) => (
                        month,
                        fixed_digits(day, 2)?,
                        Some(Duration::nanos(DAY)),
                        false,
                    ),
                    _ => return None,
                }
            }
            (None, Some(_)) => return None,
        };
        Some(Self {
            year: Some(year),
            month,
            day,
            width,
            unspecified,
        })
    }
}

impl DateComponents {
    /// A month, or a month and day, stated without a year: valid in some year, never bounded.
    fn yearless(month: &str, day: Option<&str>) -> Option<Self> {
        let month = fixed_digits(month, 2).filter(|month| (1..=12).contains(month))?;
        let (day, width) = match day {
            Some(day) => (fixed_digits(day, 2)?, Duration::nanos(DAY)),
            None => (1, Duration::months(1)),
        };
        CivilDateTime::new(LEAP_YEAR, month, day, 0, 0, 0, 0).ok()?;
        Some(Self {
            year: None,
            month,
            day,
            width: Some(width),
            unspecified: true,
        })
    }
}

struct Clock {
    hour: u8,
    minute: u8,
    second: u8,
    fraction: u32,
    width: Duration,
    offset: Option<ZoneOffset>,
}

fn parse_clock(value: &str) -> Option<Clock> {
    let (clock, offset) = if let Some(clock) = value.strip_suffix('Z') {
        (clock, Some(ZoneOffset::UTC))
    } else if let Some(position) = value.find(['+', '-']) {
        let (clock, suffix) = value.split_at(position);
        let sign = if suffix.starts_with('-') { -1 } else { 1 };
        let suffix = &suffix[1..];
        let (hour, minute) = suffix.split_once(':').unwrap_or((suffix, "00"));
        let (hour, minute) = (fixed_digits(hour, 2)?, fixed_digits(minute, 2)?);
        if minute >= 60 {
            return None;
        }
        let seconds = sign * (i32::from(hour) * 3600 + i32::from(minute) * 60);
        (clock, Some(ZoneOffset::from_seconds(seconds).ok()?))
    } else {
        (value, None)
    };

    let mut fields = clock.split(':');
    let hour = fixed_digits(fields.next()?, 2)?;
    let minute = fixed_digits(fields.next()?, 2)?;
    let Some(second) = fields.next() else {
        return Some(Clock {
            hour,
            minute,
            second: 0,
            fraction: 0,
            width: Duration::nanos(MINUTE),
            offset,
        });
    };
    if fields.next().is_some() {
        return None;
    }
    let (second, fraction, width) = match second.split_once(['.', ',']) {
        Some((second, fraction)) => (
            second,
            u32::try_from(fraction_units(fraction, SECOND)?).ok()?,
            SECOND / 10_i128.pow(fraction.len() as u32),
        ),
        None => (second, 0, SECOND),
    };
    Some(Clock {
        hour,
        minute,
        second: fixed_digits(second, 2)?,
        fraction,
        width: Duration::nanos(width),
        offset,
    })
}

fn packable_instant(nanos: i128) -> Option<TimePoint> {
    i64::try_from(nanos.div_euclid(SECOND)).ok()?;
    Some(TimePoint::Instant(nanos))
}

fn compare_points(left: TimePoint, right: TimePoint) -> Option<Ordering> {
    match (left, right) {
        (TimePoint::Civil(left), TimePoint::Civil(right)) => Some(left.cmp(&right)),
        (TimePoint::Instant(left), TimePoint::Instant(right)) => Some(left.cmp(&right)),
        _ => None,
    }
}

fn shift_months(civil: CivilDateTime, months: i64) -> Option<CivilDateTime> {
    if months == 0 {
        return Some(civil);
    }
    let (year, month, day) = civil.date();
    let (hour, minute, second, nano) = civil.clock();
    let month_index = (12 * i64::from(year) + i64::from(month) - 1).checked_add(months)?;
    let year = i32::try_from(month_index.div_euclid(12)).ok()?;
    let month = u8::try_from(month_index.rem_euclid(12) + 1).ok()?;
    let last_day = match month {
        2 if (year % 4 == 0 && year % 100 != 0) || year % 400 == 0 => 29,
        2 => 28,
        4 | 6 | 9 | 11 => 30,
        _ => 31,
    };
    CivilDateTime::new(year, month, day.min(last_day), hour, minute, second, nano).ok()
}

fn civil_nanos(civil: CivilDateTime) -> i128 {
    let (year, month, day) = civil.date();
    let (hour, minute, second, nano) = civil.clock();
    let month = i64::from(month);
    let year = i64::from(year) - i64::from(month <= 2);
    let era = year.div_euclid(400);
    let year_in_era = year.rem_euclid(400);
    let month_from_march = (month + 9) % 12;
    let day_in_year = (153 * month_from_march + 2) / 5 + i64::from(day) - 1;
    let day_in_era = 365 * year_in_era + year_in_era / 4 - year_in_era / 100 + day_in_year;
    let days = era * 146_097 + day_in_era - 719_468;
    i128::from(days) * DAY
        + i128::from(hour) * HOUR
        + i128::from(minute) * MINUTE
        + i128::from(second) * SECOND
        + i128::from(nano)
}

pub fn civil_from_nanos(nanos: i128) -> Option<CivilDateTime> {
    let days = i64::try_from(nanos.div_euclid(DAY))
        .ok()?
        .checked_add(719_468)?;
    let era = days.div_euclid(146_097);
    let day_in_era = days.rem_euclid(146_097);
    let year_in_era =
        (day_in_era - day_in_era / 1_460 + day_in_era / 36_524 - day_in_era / 146_096) / 365;
    let day_in_year = day_in_era - (365 * year_in_era + year_in_era / 4 - year_in_era / 100);
    let month_from_march = (5 * day_in_year + 2) / 153;
    let day = day_in_year - (153 * month_from_march + 2) / 5 + 1;
    let month = (month_from_march + 2) % 12 + 1;
    let year = era * 400 + year_in_era + i64::from(month <= 2);
    let clock = nanos.rem_euclid(DAY);
    CivilDateTime::new(
        i32::try_from(year).ok()?,
        u8::try_from(month).ok()?,
        u8::try_from(day).ok()?,
        u8::try_from(clock / HOUR).ok()?,
        u8::try_from(clock % HOUR / MINUTE).ok()?,
        u8::try_from(clock % MINUTE / SECOND).ok()?,
        u32::try_from(clock % SECOND).ok()?,
    )
    .ok()
}

/// Whether an EDTF value names one calendar day, or a day and time, rather
/// than a time of day (`T09:30`), a period (`2026-12-01/..`) or a coarser
/// calendar unit (`2026`, `2026-12`, a season). An unplaced day
/// (`XXXX-03-03`, `XXXX-WXX-1`) is one day too.
#[must_use]
pub fn names_calendar_point(value: &str) -> bool {
    if value.starts_with('T') || value.contains('/') {
        return false;
    }
    let date = value.split_once('T').map_or(value, |(date, _)| date);
    let date = date.trim_end_matches(['?', '~', '%']);
    let date = date.strip_prefix('-').unwrap_or(date);
    date.split('-').count() >= 3
}
