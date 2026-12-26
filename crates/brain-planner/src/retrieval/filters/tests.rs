//! Unit tests for the source- and fact-time window checks.

use brain_core::nodes::{AssertionTimeBound, AssertionTimeBounds, CreatedAt, Zone};
use brain_core::time::{TimePoint, TimePrecision, ZoneOffset};

use super::{assertion_time_matches, posted_time_matches, source_time_interval};

const SECOND: i128 = 1_000_000_000;
const HOUR: i128 = 3_600 * SECOND;
/// 2024-01-01T00:00:00Z.
const JAN_1: i128 = 1_704_067_200 * SECOND;

fn at(nanos: i128) -> TimePoint {
    TimePoint::Instant(nanos)
}

fn bounds(start: AssertionTimeBound, end: AssertionTimeBound) -> AssertionTimeBounds {
    AssertionTimeBounds::new(start, end).expect("ordered bounds")
}

#[test]
fn a_source_day_covers_its_local_day_on_the_utc_axis() {
    // 23:00Z on Jan 1 is 01:00 on Jan 2 at +02:00, so the day is Jan 2 local.
    let source = CreatedAt::new(
        at(JAN_1 + 23 * HOUR),
        TimePrecision::Day,
        Some(Zone::Offset(
            ZoneOffset::from_seconds(2 * 3_600).expect("offset"),
        )),
    )
    .expect("source time");
    let interval = source_time_interval(&source).expect("resolved day");
    assert_eq!(interval.start().point(), Some(at(JAN_1 + 22 * HOUR)));
    assert_eq!(interval.end().point(), Some(at(JAN_1 + 46 * HOUR)));
}

#[test]
fn a_fact_time_with_an_unknown_bound_matches_no_window() {
    let fact = bounds(
        AssertionTimeBound::Known(at(JAN_1)),
        AssertionTimeBound::Unknown,
    );
    assert!(!assertion_time_matches(fact, None, None));
    assert!(!assertion_time_matches(fact, Some(at(JAN_1)), None));
}

#[test]
fn an_open_ended_fact_time_matches_every_later_window() {
    let fact = bounds(
        AssertionTimeBound::Known(at(JAN_1)),
        AssertionTimeBound::Open,
    );
    assert!(assertion_time_matches(
        fact,
        Some(at(JAN_1 + 1_000 * HOUR)),
        None
    ));
    assert!(!assertion_time_matches(fact, None, Some(at(JAN_1 - HOUR))));
}

#[test]
fn a_known_fact_time_matches_only_overlapping_windows() {
    let fact = bounds(
        AssertionTimeBound::Known(at(JAN_1)),
        AssertionTimeBound::Known(at(JAN_1 + 24 * HOUR)),
    );
    assert!(assertion_time_matches(
        fact,
        Some(at(JAN_1 + HOUR)),
        Some(at(JAN_1 + 2 * HOUR))
    ));
    assert!(!assertion_time_matches(
        fact,
        Some(at(JAN_1 + 24 * HOUR)),
        None
    ));
}

#[test]
fn a_window_ending_before_it_starts_matches_nothing() {
    let fact = bounds(
        AssertionTimeBound::Known(at(JAN_1)),
        AssertionTimeBound::Open,
    );
    assert!(!assertion_time_matches(
        fact,
        Some(at(JAN_1 + 2 * HOUR)),
        Some(at(JAN_1 + HOUR))
    ));
}

#[test]
fn an_assertion_without_a_posted_time_matches_no_window() {
    assert!(!posted_time_matches(None, None, None).expect("no posting"));
}
