use super::{
    days_in_month, Alignment, AnchorFailure, Bound, CivilDateTime, Direction, EventTime,
    Expression, Hemisphere, PartOfDay, RelativeAnchor, RelativeExpression, RelativeTimeAnchor,
    Season, SourceTime, TimeAnchor, TimeExpression, TimeExtent, TimeInterval, TimePoint,
    TimePrecision, TimeUnit, UnknownTimeReason, ZoneOffset,
};
use UnknownTimeReason::{Ambiguous, MissingAnchor, Unsupported};

const SECOND: i128 = 1_000_000_000;
const MINUTE: i128 = 60 * SECOND;
const HOUR: i128 = 60 * MINUTE;
const DAY: i128 = 24 * HOUR;
const WEEK: i128 = 7 * DAY;

#[must_use]
pub fn resolve(
    expr: &TimeExpression,
    created_at: &SourceTime,
    relative: Option<RelativeTimeAnchor>,
) -> EventTime {
    resolve_in_calendar(expr, Some(created_at), relative, None)
}

#[must_use]
pub fn resolve_absolute(expr: &TimeExpression) -> EventTime {
    let Expression::Absolute {
        value,
        precision,
        quote,
    } = expr.0
    else {
        return EventTime::Unknown(MissingAnchor(AnchorFailure::Absent));
    };
    match absolute_bucket(value, precision) {
        Some(interval) => EventTime::Resolved {
            interval,
            precision,
            approximate: false,
            quote,
            anchor: TimeAnchor::Absolute,
        },
        None => EventTime::Unknown(Unsupported),
    }
}

#[must_use]
pub fn resolve_in_calendar(
    expr: &TimeExpression,
    created_at: Option<&SourceTime>,
    relative: Option<RelativeTimeAnchor>,
    hemisphere: Option<Hemisphere>,
) -> EventTime {
    match expr.0 {
        Expression::Absolute { .. } => resolve_absolute(expr),
        Expression::Relative(relative_expr) => {
            resolve_relative(relative_expr, created_at, relative, hemisphere)
                .unwrap_or_else(EventTime::Unknown)
        }
    }
}

fn absolute_bucket(value: TimePoint, precision: TimePrecision) -> Option<TimeInterval> {
    match value {
        TimePoint::Civil(at) => {
            let (start, end) = bucket(at, precision)?;
            interval(TimePoint::Civil(start), TimePoint::Civil(end))
        }
        TimePoint::Instant(nanos) => {
            let (start, end) = match fixed_width(precision) {
                Some(width) => {
                    let origin = if precision == TimePrecision::Week {
                        3 * DAY
                    } else {
                        0
                    };
                    let elapsed = nanos.checked_add(origin)?.rem_euclid(width);
                    let start = nanos.checked_sub(elapsed)?;
                    (start, start.checked_add(width)?)
                }
                None => {
                    let (start, end) = bucket(civil_from_nanos(nanos)?, precision)?;
                    (civil_nanos(start), civil_nanos(end))
                }
            };
            interval(packable_instant(start)?, packable_instant(end)?)
        }
    }
}

fn packable_instant(nanos: i128) -> Option<TimePoint> {
    i64::try_from(nanos.div_euclid(SECOND)).ok()?;
    Some(TimePoint::Instant(nanos))
}

fn interval(start: TimePoint, end: TimePoint) -> Option<TimeInterval> {
    TimeInterval::new(Bound::Closed(start), Bound::Closed(end)).ok()
}

#[derive(Clone, Copy)]
struct LocalTime {
    at: CivilDateTime,
    zone: Option<ZoneOffset>,
}

impl LocalTime {
    fn new(point: TimePoint, zone: Option<ZoneOffset>) -> Result<Self, UnknownTimeReason> {
        match point {
            TimePoint::Civil(at) => Ok(Self { at, zone: None }),
            TimePoint::Instant(nanos) => {
                let zone = zone.ok_or(Ambiguous)?;
                let local = nanos.checked_add(zone_nanos(zone)).ok_or(Unsupported)?;
                let at = civil_from_nanos(local).ok_or(Unsupported)?;
                Ok(Self {
                    at,
                    zone: Some(zone),
                })
            }
        }
    }

    fn point(self, at: CivilDateTime) -> Option<TimePoint> {
        match self.zone {
            Some(zone) => packable_instant(civil_nanos(at) - zone_nanos(zone)),
            None => Some(TimePoint::Civil(at)),
        }
    }
}

fn zone_nanos(zone: ZoneOffset) -> i128 {
    i128::from(zone.seconds_east()) * SECOND
}

struct Anchor {
    point: TimePoint,
    precision: TimePrecision,
    zone: Option<ZoneOffset>,
    provenance: TimeAnchor,
    approximate: bool,
}

impl Anchor {
    fn get(
        requested: RelativeAnchor,
        created_at: Option<&SourceTime>,
        relative: Option<RelativeTimeAnchor>,
    ) -> Result<Self, UnknownTimeReason> {
        match requested {
            RelativeAnchor::CreatedAt => {
                let source = created_at.ok_or(MissingAnchor(AnchorFailure::Absent))?;
                Ok(Self {
                    point: source.point(),
                    precision: source.precision(),
                    zone: source.zone(),
                    provenance: TimeAnchor::CreatedAt,
                    approximate: false,
                })
            }
            RelativeAnchor::Assertion(id) => {
                let target = relative
                    .filter(|target| target.local_id == id)
                    .ok_or(MissingAnchor(AnchorFailure::Absent))?;
                let (Bound::Closed(point), Bound::Closed(_)) =
                    (target.interval.start(), target.interval.end())
                else {
                    return Err(MissingAnchor(AnchorFailure::AnchorTooCoarse));
                };
                Ok(Self {
                    point,
                    precision: target.precision,
                    zone: target.zone,
                    provenance: TimeAnchor::RelativeTo(id),
                    approximate: target.approximate,
                })
            }
        }
    }
}

fn resolve_relative(
    expr: RelativeExpression,
    created_at: Option<&SourceTime>,
    relative: Option<RelativeTimeAnchor>,
    hemisphere: Option<Hemisphere>,
) -> Result<EventTime, UnknownTimeReason> {
    let anchor = Anchor::get(expr.anchor, created_at, relative)?;
    let calendar = if let Alignment::Season(_) = expr.align {
        Some(hemisphere.ok_or(Ambiguous)?)
    } else {
        None
    };
    let local = LocalTime::new(anchor.point, anchor.zone)?;
    let minimum = match expr.align {
        Alignment::None => expr.unit.precision(),
        Alignment::PartOfDay(PartOfDay::Night) => TimePrecision::Hour,
        Alignment::Weekday(_) | Alignment::PartOfDay(_) => TimePrecision::Day,
        Alignment::Month(_) if expr.direction == Direction::Within => TimePrecision::Year,
        Alignment::Month(_) => TimePrecision::Month,
        Alignment::Season(_) => TimePrecision::Month,
    };

    let (start, end, precision) = if let (Direction::Within, 0, TimeExtent::Duration(count, unit)) =
        (expr.direction, expr.offset, expr.span)
    {
        let minimum = minimum.max(unit.precision());
        if anchor.precision < minimum {
            return Err(MissingAnchor(AnchorFailure::AnchorTooCoarse));
        }
        let end = bucket(local.at, anchor.precision).ok_or(Unsupported)?.0;
        let start = add_units(end, -i64::from(count.get()), unit).ok_or(Unsupported)?;
        (start, end, expr.unit.precision())
    } else {
        if anchor.precision < minimum {
            return Err(MissingAnchor(AnchorFailure::AnchorTooCoarse));
        }
        let (start, end, precision) =
            relative_bucket(local.at, expr, calendar).ok_or(Unsupported)?;
        let end = match expr.span {
            TimeExtent::Point => end,
            TimeExtent::Duration(count, unit) => {
                add_units(start, i64::from(count.get()), unit).ok_or(Unsupported)?
            }
        };
        (start, end, precision)
    };

    let interval = local
        .point(start)
        .zip(local.point(end))
        .and_then(|(start, end)| interval(start, end))
        .ok_or(Unsupported)?;
    Ok(EventTime::Resolved {
        interval,
        precision,
        approximate: expr.approximate || anchor.approximate,
        quote: expr.quote,
        anchor: anchor.provenance,
    })
}

fn relative_bucket(
    at: CivilDateTime,
    expr: RelativeExpression,
    hemisphere: Option<Hemisphere>,
) -> Option<(CivilDateTime, CivilDateTime, TimePrecision)> {
    let offset = i64::from(expr.offset);
    let signed = signed_offset(offset, expr.direction);
    let precision = match expr.align {
        Alignment::None => expr.unit.precision(),
        Alignment::Weekday(_) => TimePrecision::Day,
        Alignment::PartOfDay(_) => TimePrecision::PartOfDay,
        Alignment::Season(_) => TimePrecision::Season,
        Alignment::Month(_) => TimePrecision::Month,
    };
    let (start, end) = match expr.align {
        Alignment::None => bucket(add_units(at, signed, expr.unit)?, precision)?,
        Alignment::PartOfDay(part) => part_of_day(add_units(at, signed, expr.unit)?, part)?,
        Alignment::Weekday(day) => {
            let index = weekday(at);
            let distance = i64::from(day) - 1 - index;
            let delta = match expr.direction {
                Direction::Within => distance + offset * 7,
                Direction::Past => {
                    -((-distance - 1).rem_euclid(7) + 1) - extra_occurrences(offset) * 7
                }
                Direction::Future => {
                    (distance - 1).rem_euclid(7) + 1 + extra_occurrences(offset) * 7
                }
            };
            let start = add_nanos(midnight(at), i128::from(delta) * DAY)?;
            (start, add_nanos(start, DAY)?)
        }
        Alignment::Season(season) => {
            let month = season_month(season, hemisphere?);
            named_months(at, month, 3, expr.direction, offset)?
        }
        Alignment::Month(month) => named_months(at, month, 1, expr.direction, offset)?,
    };
    Some((start, end, precision))
}

const fn signed_offset(magnitude: i64, direction: Direction) -> i64 {
    match direction {
        Direction::Past => -magnitude,
        Direction::Future | Direction::Within => magnitude,
    }
}

/// A directional named occurrence starts at the nearest eligible occurrence.
fn extra_occurrences(offset: i64) -> i64 {
    offset.saturating_sub(1).max(0)
}

fn named_months(
    at: CivilDateTime,
    month: u8,
    width: i64,
    direction: Direction,
    offset: i64,
) -> Option<(CivilDateTime, CivilDateTime)> {
    let current = month_index(at.year, at.month);
    let named = month_index(at.year, month);
    let selected = match direction {
        Direction::Within => {
            let wraps = i64::from(month) + width > 13 && current + 12 < named + width;
            named + (offset - i64::from(wraps)) * 12
        }
        Direction::Past => {
            let shift = i64::from(named + width > current) + extra_occurrences(offset);
            named - shift * 12
        }
        Direction::Future => {
            let shift = i64::from(named <= current) + extra_occurrences(offset);
            named + shift * 12
        }
    };
    Some((month_start(selected)?, month_start(selected + width)?))
}

fn season_month(season: Season, hemisphere: Hemisphere) -> u8 {
    let month = match season {
        Season::Spring => 3,
        Season::Summer => 6,
        Season::Autumn => 9,
        Season::Winter => 12,
    };
    match hemisphere {
        Hemisphere::Northern => month,
        Hemisphere::Southern => (month + 5) % 12 + 1,
    }
}

fn bucket(at: CivilDateTime, precision: TimePrecision) -> Option<(CivilDateTime, CivilDateTime)> {
    let months = match precision {
        TimePrecision::Year => 12,
        TimePrecision::Season => 3,
        TimePrecision::Month => 1,
        TimePrecision::PartOfDay => return part_of_day(at, containing_part(at.hour)),
        _ => {
            let width = fixed_width(precision)?;
            let start = if precision == TimePrecision::Week {
                add_nanos(midnight(at), -i128::from(weekday(at)) * DAY)?
            } else {
                let nanos = civil_nanos(at);
                civil_from_nanos(nanos - nanos.rem_euclid(width))?
            };
            return Some((start, add_nanos(start, width)?));
        }
    };
    let origin = month_index(
        1970,
        if precision == TimePrecision::Season {
            3
        } else {
            1
        },
    );
    let index = month_index(at.year, at.month);
    let start = index - (index - origin).rem_euclid(months);
    Some((month_start(start)?, month_start(start + months)?))
}

fn fixed_width(precision: TimePrecision) -> Option<i128> {
    match precision {
        TimePrecision::Week => Some(WEEK),
        TimePrecision::Day => Some(DAY),
        TimePrecision::Hour => Some(HOUR),
        TimePrecision::Minute => Some(MINUTE),
        TimePrecision::Second => Some(SECOND),
        TimePrecision::Nanos => Some(1),
        _ => None,
    }
}

/// ISO weekdays are numbered from Monday.
fn weekday(at: CivilDateTime) -> i64 {
    (days_from_civil(at) + 3).rem_euclid(7)
}

fn containing_part(hour: u8) -> PartOfDay {
    match hour {
        6..=11 => PartOfDay::Morning,
        12..=17 => PartOfDay::Afternoon,
        18..=21 => PartOfDay::Evening,
        _ => PartOfDay::Night,
    }
}

fn part_of_day(at: CivilDateTime, part: PartOfDay) -> Option<(CivilDateTime, CivilDateTime)> {
    let (hour, width) = match part {
        PartOfDay::Morning => (6, 6),
        PartOfDay::Afternoon => (12, 6),
        PartOfDay::Evening => (18, 4),
        PartOfDay::Night => (if at.hour < 6 { -2 } else { 22 }, 8),
    };
    let start = add_nanos(midnight(at), hour * HOUR)?;
    Some((start, add_nanos(start, width * HOUR)?))
}

fn midnight(at: CivilDateTime) -> CivilDateTime {
    CivilDateTime {
        hour: 0,
        minute: 0,
        second: 0,
        nanosecond: 0,
        ..at
    }
}

fn month_index(year: i32, month: u8) -> i64 {
    12 * i64::from(year) + i64::from(month) - 1
}

fn month_start(index: i64) -> Option<CivilDateTime> {
    let (year, month) = year_month(index)?;
    CivilDateTime::new(year, month, 1, 0, 0, 0, 0).ok()
}

fn year_month(index: i64) -> Option<(i32, u8)> {
    let year = i32::try_from(index.div_euclid(12)).ok()?;
    let month = u8::try_from(index.rem_euclid(12) + 1).ok()?;
    Some((year, month))
}

fn add_units(at: CivilDateTime, count: i64, unit: TimeUnit) -> Option<CivilDateTime> {
    let width = match unit {
        TimeUnit::Month => return add_months(at, count),
        TimeUnit::Year => return add_months(at, count * 12),
        TimeUnit::Week => WEEK,
        TimeUnit::Day => DAY,
        TimeUnit::Hour => HOUR,
        TimeUnit::Minute => MINUTE,
    };
    add_nanos(at, i128::from(count) * width)
}

fn add_months(at: CivilDateTime, months: i64) -> Option<CivilDateTime> {
    let index = month_index(at.year, at.month).checked_add(months)?;
    let (year, month) = year_month(index)?;
    let day = at.day.min(days_in_month(year, month));
    CivilDateTime::new(
        year,
        month,
        day,
        at.hour,
        at.minute,
        at.second,
        at.nanosecond,
    )
    .ok()
}

fn add_nanos(at: CivilDateTime, nanos: i128) -> Option<CivilDateTime> {
    civil_from_nanos(civil_nanos(at).checked_add(nanos)?)
}

/// Nanoseconds from the Unix epoch to `at` read as UTC.
pub fn civil_nanos(at: CivilDateTime) -> i128 {
    i128::from(days_from_civil(at)) * DAY
        + i128::from(at.hour) * HOUR
        + i128::from(at.minute) * MINUTE
        + i128::from(at.second) * SECOND
        + i128::from(at.nanosecond)
}

fn civil_from_nanos(nanos: i128) -> Option<CivilDateTime> {
    let days = i64::try_from(nanos.div_euclid(DAY)).ok()?;
    let (year, month, day) = civil_from_days(days)?;
    let clock = nanos.rem_euclid(DAY);
    CivilDateTime::new(
        year,
        month,
        day,
        u8::try_from(clock / HOUR).ok()?,
        u8::try_from(clock % HOUR / MINUTE).ok()?,
        u8::try_from(clock % MINUTE / SECOND).ok()?,
        u32::try_from(clock % SECOND).ok()?,
    )
    .ok()
}

/// Days from 1970-01-01 to a proleptic Gregorian date.
fn days_from_civil(at: CivilDateTime) -> i64 {
    let month = i64::from(at.month);
    let year = i64::from(at.year) - i64::from(month <= 2);
    let era = year.div_euclid(400);
    let year_of_era = year - era * 400;
    let month_from_march = (month + 9) % 12;
    let day_of_year = (153 * month_from_march + 2) / 5 + i64::from(at.day) - 1;
    let day_of_era = year_of_era * 365 + year_of_era / 4 - year_of_era / 100 + day_of_year;
    era * 146_097 + day_of_era - 719_468
}

fn civil_from_days(days: i64) -> Option<(i32, u8, u8)> {
    let shifted = days.checked_add(719_468)?;
    let era = shifted.div_euclid(146_097);
    let day_of_era = shifted.rem_euclid(146_097);
    let year_of_era =
        (day_of_era - day_of_era / 1_460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let month_from_march = (5 * day_of_year + 2) / 153;
    let day = day_of_year - (153 * month_from_march + 2) / 5 + 1;
    let month = if month_from_march < 10 {
        month_from_march + 3
    } else {
        month_from_march - 9
    };
    let year = year_of_era + era * 400 + i64::from(month <= 2);
    Some((
        i32::try_from(year).ok()?,
        u8::try_from(month).ok()?,
        u8::try_from(day).ok()?,
    ))
}
