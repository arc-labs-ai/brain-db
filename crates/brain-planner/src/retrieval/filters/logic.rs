//! Source- and fact-time window checks, and the readers that open a memory
//! row's source context.
//!
//! A window is `[from, through]` on the source's own clock. A source time
//! matches at its stated precision, a fact time only through known or
//! explicitly open bounds, and a civil time never compares with an instant.

use std::cmp::Ordering;

use brain_core::nodes::{AssertionTimeBound, AssertionTimeBounds, CreatedAt, SourceContext, Zone};
use brain_core::time::{
    resolve_absolute, Bound, EventTime, Span, TimeExpression, TimeInterval, TimePoint,
};
use brain_metadata::tables::memory::MemoryMetadata;
use brain_metadata::tables::memory_payload::MemoryPayloadError;
use brain_metadata::{
    EventPostingTime, RowScope, SpaceDerivationError, SubjectDataKeys, TextReader,
};
use redb::ReadTransaction;

/// The source's own creation time, read from its sealed source context.
pub fn read_created_at(
    txn: &ReadTransaction,
    row: &MemoryMetadata,
    keys: Option<&dyn SubjectDataKeys>,
) -> Result<Option<CreatedAt>, MemoryPayloadError> {
    Ok(read_source_context(txn, row, keys)?.and_then(|context| context.created_at().cloned()))
}

/// The row's source context, opened with its stored text; `None` when the row
/// declares none.
pub fn read_source_context(
    txn: &ReadTransaction,
    row: &MemoryMetadata,
    keys: Option<&dyn SubjectDataKeys>,
) -> Result<Option<SourceContext>, MemoryPayloadError> {
    if row.sealed_source_context().is_empty() {
        return Ok(None);
    }
    let scope = RowScope::from_bytes(row.namespace_id, row.space_id_bytes);
    let text = TextReader::open(txn, keys, scope)?
        .get_string_of_row(row)?
        .unwrap_or_default();
    row.open_source_context(keys, &text)
}

/// The interval a source time covers at its stated precision, on the UTC
/// instant axis when the source carries a zone offset.
pub fn source_time_interval(source: &CreatedAt) -> Option<TimeInterval> {
    let (point, zone_nanos) = match (source.value(), source.zone()) {
        (TimePoint::Instant(nanos), Some(Zone::Offset(offset))) => {
            let offset = i128::from(offset.seconds_east()) * 1_000_000_000;
            (TimePoint::Instant(nanos.checked_add(offset)?), offset)
        }
        (point, _) => (point, 0),
    };
    let expression = TimeExpression::absolute(point, source.precision(), Span::new(0, 1).ok()?);
    let EventTime::Resolved { interval, .. } = resolve_absolute(&expression) else {
        return None;
    };
    if zone_nanos == 0 {
        return Some(interval);
    }
    let to_instant = |bound: Bound| match bound.point()? {
        TimePoint::Instant(nanos) => Some(Bound::Closed(TimePoint::Instant(
            nanos.checked_sub(zone_nanos)?,
        ))),
        TimePoint::Civil(_) => None,
    };
    TimeInterval::new(to_instant(interval.start())?, to_instant(interval.end())?).ok()
}

fn time_interval_matches(
    interval: TimeInterval,
    from: Option<TimePoint>,
    through: Option<TimePoint>,
) -> bool {
    let start = interval.start().point();
    let end = interval.end().point();
    let basis = start.or(end).expect("a time interval has a finite bound");
    if let (Some(from), Some(through)) = (from, through) {
        if !matches!(
            compare_time(from, through),
            Some(Ordering::Less | Ordering::Equal)
        ) {
            return false;
        }
    }
    from.is_none_or(|from| {
        compare_time(from, basis).is_some()
            && end.is_none_or(|end| compare_time(from, end) == Some(Ordering::Less))
    }) && through.is_none_or(|through| {
        compare_time(through, basis).is_some()
            && start.is_none_or(|start| {
                matches!(
                    compare_time(start, through),
                    Some(Ordering::Less | Ordering::Equal)
                )
            })
    })
}

/// Only known and explicitly open bounds establish overlap with a fact-time window.
pub fn assertion_time_matches(
    bounds: AssertionTimeBounds,
    from: Option<TimePoint>,
    through: Option<TimePoint>,
) -> bool {
    let bound = |bound| match bound {
        AssertionTimeBound::Known(point) => Some(Bound::Closed(point)),
        AssertionTimeBound::Open => Some(Bound::Open),
        AssertionTimeBound::Uncertain(_)
        | AssertionTimeBound::Unknown
        | AssertionTimeBound::Unresolved => None,
    };
    let (Some(start), Some(end)) = (bound(bounds.start()), bound(bounds.end())) else {
        return false;
    };
    TimeInterval::new(start, end)
        .is_ok_and(|interval| time_interval_matches(interval, from, through))
}

/// An assertion's posted event time matches like any fact time; an assertion
/// with no posted time matches no window.
pub fn posted_time_matches(
    time: Option<EventPostingTime>,
    from: Option<TimePoint>,
    through: Option<TimePoint>,
) -> Result<bool, SpaceDerivationError> {
    let Some(time) = time else {
        return Ok(false);
    };
    use brain_core::nodes::{AssertionTimeAxis, ProjectedAssertionTime};

    Ok(matches!(time.projected()?, ProjectedAssertionTime::Stated {
        axis: AssertionTimeAxis::Occurred, bounds, ..
    } if assertion_time_matches(bounds, from, through)))
}

fn compare_time(left: TimePoint, right: TimePoint) -> Option<Ordering> {
    match (left, right) {
        (TimePoint::Civil(left), TimePoint::Civil(right)) => Some(left.cmp(&right)),
        (TimePoint::Instant(left), TimePoint::Instant(right)) => Some(left.cmp(&right)),
        _ => None,
    }
}

#[cfg(test)]
#[path = "tests.rs"]
mod tests;
