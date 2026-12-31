mod clock;
mod recurrence;
mod region;
mod resolve;
mod unplaced;

use std::num::NonZeroU32;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

pub use clock::ClockTime;
pub use recurrence::{
    Frequency, RecurrenceRule, RecurrenceRuleError, Weekday, WeekdayNum, MAX_RULE_BYTES,
};
pub use region::Hemisphere;
pub use resolve::{resolve, resolve_absolute, resolve_in_calendar};
pub use unplaced::{EdtfQualifier, UnplacedDate, UnplacedTime};

#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
pub enum TimeError {
    #[error("invalid Gregorian date or civil clock time")]
    CivilDateTimeOutOfRange,
    #[error("fixed offset must be less than 24 hours east or west of UTC")]
    OffsetOutOfRange,
    #[error(
        "an interval needs at least one bound and two bounds must be ordered on one time basis"
    )]
    InvalidIntervalBounds,
    #[error("invalid relative offset, calendar alignment or extent")]
    MalformedRelativeExpression,
    #[error("a local assertion anchor needs resolved time and a zone is valid only for instants")]
    UnusableAssertionAnchor,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
pub enum SpanError {
    #[error("span start {start} must precede its end {end}")]
    InvalidSpan { start: u32, end: u32 },
    #[error("span {start}..{end} is outside the source or splits a UTF-8 character")]
    InvalidSourceRange { start: u32, end: u32 },
}

/// A nonempty half-open byte range in the source utterance.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(try_from = "SpanBounds")]
pub struct Span {
    start: u32,
    end: u32,
}

impl Span {
    pub const fn new(start: u32, end: u32) -> Result<Self, SpanError> {
        if start >= end {
            return Err(SpanError::InvalidSpan { start, end });
        }
        Ok(Self { start, end })
    }

    #[must_use]
    pub const fn start(self) -> u32 {
        self.start
    }

    #[must_use]
    pub const fn end(self) -> u32 {
        self.end
    }

    pub fn slice(self, text: &str) -> Result<&str, SpanError> {
        text.get(self.start as usize..self.end as usize)
            .ok_or(SpanError::InvalidSourceRange {
                start: self.start,
                end: self.end,
            })
    }
}

#[derive(Deserialize, JsonSchema)]
#[schemars(deny_unknown_fields)]
struct SpanBounds {
    start: u32,
    end: u32,
}

impl TryFrom<SpanBounds> for Span {
    type Error = SpanError;

    fn try_from(bounds: SpanBounds) -> Result<Self, Self::Error> {
        Self::new(bounds.start, bounds.end)
    }
}

/// A Gregorian date and clock reading in a local civil frame.
#[derive(
    Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize, JsonSchema,
)]
#[serde(try_from = "CivilDateTimeFields")]
pub struct CivilDateTime {
    year: i32,
    month: u8,
    day: u8,
    hour: u8,
    minute: u8,
    second: u8,
    nanosecond: u32,
}

#[derive(Deserialize, JsonSchema)]
#[schemars(deny_unknown_fields)]
struct CivilDateTimeFields {
    year: i32,
    month: u8,
    day: u8,
    hour: u8,
    minute: u8,
    second: u8,
    nanosecond: u32,
}

impl TryFrom<CivilDateTimeFields> for CivilDateTime {
    type Error = TimeError;

    fn try_from(value: CivilDateTimeFields) -> Result<Self, Self::Error> {
        Self::new(
            value.year,
            value.month,
            value.day,
            value.hour,
            value.minute,
            value.second,
            value.nanosecond,
        )
    }
}

impl CivilDateTime {
    pub fn new(
        year: i32,
        month: u8,
        day: u8,
        hour: u8,
        minute: u8,
        second: u8,
        nanosecond: u32,
    ) -> Result<Self, TimeError> {
        if !(1..=12).contains(&month)
            || !(1..=days_in_month(year, month)).contains(&day)
            || hour >= 24
            || minute >= 60
            || second >= 60
            || nanosecond >= 1_000_000_000
        {
            return Err(TimeError::CivilDateTimeOutOfRange);
        }
        Ok(Self {
            year,
            month,
            day,
            hour,
            minute,
            second,
            nanosecond,
        })
    }

    #[must_use]
    pub const fn date(self) -> (i32, u8, u8) {
        (self.year, self.month, self.day)
    }

    #[must_use]
    pub const fn clock(self) -> (u8, u8, u8, u32) {
        (self.hour, self.minute, self.second, self.nanosecond)
    }

    /// Nanoseconds from the Unix epoch to this civil time read as UTC.
    #[must_use]
    pub fn utc_nanos(self) -> i128 {
        resolve::civil_nanos(self)
    }
}

fn days_in_month(year: i32, month: u8) -> u8 {
    match month {
        2 if (year % 4 == 0 && year % 100 != 0) || year % 400 == 0 => 29,
        2 => 28,
        4 | 6 | 9 | 11 => 30,
        _ => 31,
    }
}

/// An instant in Unix nanoseconds or a civil time whose UTC offset is unknown.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq, Serialize, Deserialize)]
pub enum TimePoint {
    Instant(i128),
    Civil(CivilDateTime),
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq, Serialize, Deserialize)]
pub enum Bound {
    Closed(TimePoint),
    Open,
}

impl Bound {
    #[must_use]
    pub const fn point(self) -> Option<TimePoint> {
        match self {
            Self::Closed(point) => Some(point),
            Self::Open => None,
        }
    }
}

/// The lower endpoint is inclusive and the upper endpoint is exclusive.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "TimeIntervalFields")]
pub struct TimeInterval {
    start: Bound,
    end: Bound,
}

#[derive(Deserialize)]
struct TimeIntervalFields {
    start: Bound,
    end: Bound,
}

impl TryFrom<TimeIntervalFields> for TimeInterval {
    type Error = TimeError;

    fn try_from(value: TimeIntervalFields) -> Result<Self, Self::Error> {
        Self::new(value.start, value.end)
    }
}

impl TimeInterval {
    pub fn new(start: Bound, end: Bound) -> Result<Self, TimeError> {
        let valid = match (start, end) {
            (Bound::Open, Bound::Open) => false,
            (Bound::Open, _) | (_, Bound::Open) => true,
            (Bound::Closed(TimePoint::Instant(start)), Bound::Closed(TimePoint::Instant(end))) => {
                start < end
            }
            (Bound::Closed(TimePoint::Civil(start)), Bound::Closed(TimePoint::Civil(end))) => {
                start < end
            }
            _ => false,
        };
        if !valid {
            return Err(TimeError::InvalidIntervalBounds);
        }
        Ok(Self { start, end })
    }

    #[must_use]
    pub const fn start(self) -> Bound {
        self.start
    }

    #[must_use]
    pub const fn end(self) -> Bound {
        self.end
    }
}

#[derive(
    Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize, JsonSchema,
)]
pub enum TimePrecision {
    Year,
    Season,
    Month,
    Week,
    Day,
    PartOfDay,
    Hour,
    Minute,
    Second,
    Nanos,
    Unknown,
    UnknownWithinRange,
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "i32")]
pub struct ZoneOffset(i32);

impl ZoneOffset {
    pub const UTC: Self = Self(0);

    pub const fn from_seconds(seconds_east: i32) -> Result<Self, TimeError> {
        if seconds_east <= -86_400 || seconds_east >= 86_400 {
            return Err(TimeError::OffsetOutOfRange);
        }
        Ok(Self(seconds_east))
    }

    #[must_use]
    pub const fn seconds_east(self) -> i32 {
        self.0
    }
}

impl TryFrom<i32> for ZoneOffset {
    type Error = TimeError;

    fn try_from(seconds_east: i32) -> Result<Self, Self::Error> {
        Self::from_seconds(seconds_east)
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq, Serialize, Deserialize)]
pub enum SourceTime {
    Civil {
        dt: CivilDateTime,
        precision: TimePrecision,
    },
    Instant {
        nanos: i128,
        precision: TimePrecision,
        zone: Option<ZoneOffset>,
    },
}

impl SourceTime {
    #[must_use]
    pub const fn point(self) -> TimePoint {
        match self {
            Self::Civil { dt, .. } => TimePoint::Civil(dt),
            Self::Instant { nanos, .. } => TimePoint::Instant(nanos),
        }
    }

    #[must_use]
    pub const fn precision(self) -> TimePrecision {
        match self {
            Self::Civil { precision, .. } | Self::Instant { precision, .. } => precision,
        }
    }

    #[must_use]
    pub const fn zone(self) -> Option<ZoneOffset> {
        match self {
            Self::Civil { .. } => None,
            Self::Instant { zone, .. } => zone,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq, Serialize, Deserialize, JsonSchema)]
pub enum RelativeAnchor {
    CreatedAt,
    Assertion(u32),
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq, Serialize, Deserialize, JsonSchema)]
pub enum TimeUnit {
    Day,
    Week,
    Month,
    Year,
    Hour,
    Minute,
}

impl TimeUnit {
    const fn precision(self) -> TimePrecision {
        match self {
            Self::Day => TimePrecision::Day,
            Self::Week => TimePrecision::Week,
            Self::Month => TimePrecision::Month,
            Self::Year => TimePrecision::Year,
            Self::Hour => TimePrecision::Hour,
            Self::Minute => TimePrecision::Minute,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq, Serialize, Deserialize, JsonSchema)]
pub enum Alignment {
    None,
    Weekday(u8),
    PartOfDay(PartOfDay),
    Season(Season),
    Month(u8),
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq, Serialize, Deserialize, JsonSchema)]
pub enum PartOfDay {
    Morning,
    Afternoon,
    Evening,
    Night,
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq, Serialize, Deserialize, JsonSchema)]
pub enum Season {
    Spring,
    Summer,
    Autumn,
    Winter,
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq, Serialize, Deserialize, JsonSchema)]
pub enum Direction {
    Past,
    Future,
    Within,
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq, Serialize, Deserialize)]
pub enum TimeExtent {
    Point,
    Duration(NonZeroU32, TimeUnit),
}

/// A cited expression whose offset, alignment and extent agree.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "Expression")]
pub struct TimeExpression(Expression);

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
enum Expression {
    Absolute {
        value: TimePoint,
        precision: TimePrecision,
        quote: Span,
    },
    Relative(RelativeExpression),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct RelativeExpression {
    anchor: RelativeAnchor,
    offset: i32,
    unit: TimeUnit,
    align: Alignment,
    direction: Direction,
    span: TimeExtent,
    approximate: bool,
    quote: Span,
}

impl TimeExpression {
    #[must_use]
    pub const fn absolute(value: TimePoint, precision: TimePrecision, quote: Span) -> Self {
        Self(Expression::Absolute {
            value,
            precision,
            quote,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn relative(
        anchor: RelativeAnchor,
        offset: i32,
        unit: TimeUnit,
        align: Alignment,
        direction: Direction,
        span: TimeExtent,
        approximate: bool,
        quote: Span,
    ) -> Result<Self, TimeError> {
        let valid_alignment = match align {
            Alignment::None => true,
            Alignment::Weekday(day) => {
                (1..=7).contains(&day) && matches!(unit, TimeUnit::Day | TimeUnit::Week)
            }
            Alignment::PartOfDay(_) => unit == TimeUnit::Day,
            Alignment::Season(_) => matches!(unit, TimeUnit::Month | TimeUnit::Year),
            Alignment::Month(month) => {
                (1..=12).contains(&month) && matches!(unit, TimeUnit::Month | TimeUnit::Year)
            }
        };
        let duration_ending_at_anchor = direction == Direction::Within
            && offset == 0
            && matches!(span, TimeExtent::Duration(..));
        if offset < 0 || !valid_alignment || (duration_ending_at_anchor && align != Alignment::None)
        {
            return Err(TimeError::MalformedRelativeExpression);
        }
        Ok(Self(Expression::Relative(RelativeExpression {
            anchor,
            offset,
            unit,
            align,
            direction,
            span,
            approximate,
            quote,
        })))
    }

    #[must_use]
    pub const fn quote(self) -> Span {
        match self.0 {
            Expression::Absolute { quote, .. }
            | Expression::Relative(RelativeExpression { quote, .. }) => quote,
        }
    }

    #[must_use]
    pub const fn relative_anchor(self) -> Option<RelativeAnchor> {
        match self.0 {
            Expression::Absolute { .. } => None,
            Expression::Relative(RelativeExpression { anchor, .. }) => Some(anchor),
        }
    }

    pub fn remap_assertion_anchor(&mut self, map: impl FnOnce(u32) -> u32) {
        if let Expression::Relative(RelativeExpression {
            anchor: RelativeAnchor::Assertion(id),
            ..
        }) = &mut self.0
        {
            *id = map(*id);
        }
    }
}

impl TryFrom<Expression> for TimeExpression {
    type Error = TimeError;

    fn try_from(expression: Expression) -> Result<Self, Self::Error> {
        match expression {
            Expression::Absolute {
                value,
                precision,
                quote,
            } => Ok(Self::absolute(value, precision, quote)),
            Expression::Relative(RelativeExpression {
                anchor,
                offset,
                unit,
                align,
                direction,
                span,
                approximate,
                quote,
            }) => Self::relative(
                anchor,
                offset,
                unit,
                align,
                direction,
                span,
                approximate,
                quote,
            ),
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq, Serialize, Deserialize)]
pub enum TimeAnchor {
    Absolute,
    CreatedAt,
    RelativeTo(u32),
    AfterAssertion(u32),
    BetweenAssertions { start: u32, end: u32 },
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq, Serialize, Deserialize)]
pub enum AnchorFailure {
    Absent,
    AnchorTooCoarse,
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq, Serialize, Deserialize)]
pub enum UnknownTimeReason {
    NoExpression,
    MissingAnchor(AnchorFailure),
    Ambiguous,
    Unsupported,
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EventTime {
    Resolved {
        interval: TimeInterval,
        precision: TimePrecision,
        approximate: bool,
        quote: Span,
        anchor: TimeAnchor,
    },
    ObservedAt,
    Unknown(UnknownTimeReason),
}

impl EventTime {
    #[must_use]
    pub const fn observed_as_of(created_at: Option<&SourceTime>) -> Self {
        if created_at.is_some() {
            Self::ObservedAt
        } else {
            Self::Unknown(UnknownTimeReason::MissingAnchor(AnchorFailure::Absent))
        }
    }

    #[must_use]
    pub fn valid_from(self) -> Self {
        match self {
            Self::Resolved {
                interval,
                precision,
                approximate,
                quote,
                anchor,
            } => Self::from_bounds(
                interval.start(),
                Bound::Open,
                precision,
                approximate,
                quote,
                anchor,
            ),
            Self::ObservedAt => Self::Unknown(UnknownTimeReason::Unsupported),
            Self::Unknown(_) => self,
        }
    }

    #[must_use]
    pub fn valid_until(self) -> Self {
        match self {
            Self::Resolved {
                interval,
                precision,
                approximate,
                quote,
                anchor,
            } => Self::from_bounds(
                Bound::Open,
                interval.end(),
                precision,
                approximate,
                quote,
                anchor,
            ),
            Self::ObservedAt => Self::Unknown(UnknownTimeReason::Unsupported),
            Self::Unknown(_) => self,
        }
    }

    fn from_bounds(
        start: Bound,
        end: Bound,
        precision: TimePrecision,
        approximate: bool,
        quote: Span,
        anchor: TimeAnchor,
    ) -> Self {
        match TimeInterval::new(start, end) {
            Ok(interval) => Self::Resolved {
                interval,
                precision,
                approximate,
                quote,
                anchor,
            },
            Err(_) => Self::Unknown(UnknownTimeReason::Unsupported),
        }
    }
}

/// The cited time of an assertion in the same source utterance.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RelativeTimeAnchor {
    local_id: u32,
    interval: TimeInterval,
    precision: TimePrecision,
    approximate: bool,
    zone: Option<ZoneOffset>,
}

impl RelativeTimeAnchor {
    pub fn new(
        local_id: u32,
        time: EventTime,
        zone: Option<ZoneOffset>,
    ) -> Result<Self, TimeError> {
        let EventTime::Resolved {
            interval,
            precision,
            approximate,
            ..
        } = time
        else {
            return Err(TimeError::UnusableAssertionAnchor);
        };
        if zone.is_some()
            && matches!(
                interval.start().point().or(interval.end().point()),
                Some(TimePoint::Civil(_))
            )
        {
            return Err(TimeError::UnusableAssertionAnchor);
        }
        Ok(Self {
            local_id,
            interval,
            precision,
            approximate,
            zone,
        })
    }

    /// A coarse referenced time establishes only the earliest possible lower bound.
    #[must_use]
    pub fn after(self, quote: Span) -> EventTime {
        if self.interval.start() == Bound::Open {
            return EventTime::Unknown(UnknownTimeReason::MissingAnchor(
                AnchorFailure::AnchorTooCoarse,
            ));
        }
        EventTime::from_bounds(
            self.interval.start(),
            Bound::Open,
            self.precision,
            self.approximate,
            quote,
            TimeAnchor::AfterAssertion(self.local_id),
        )
    }

    /// A cited range runs from the start of one assertion to the start of another.
    #[must_use]
    pub fn between(self, end: Self, quote: Span) -> EventTime {
        if self.interval.start() == Bound::Open || end.interval.start() == Bound::Open {
            return EventTime::Unknown(UnknownTimeReason::MissingAnchor(
                AnchorFailure::AnchorTooCoarse,
            ));
        }
        EventTime::from_bounds(
            self.interval.start(),
            end.interval.start(),
            self.precision.min(end.precision),
            self.approximate || end.approximate,
            quote,
            TimeAnchor::BetweenAssertions {
                start: self.local_id,
                end: end.local_id,
            },
        )
    }
}
