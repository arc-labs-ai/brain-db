#![cfg(target_os = "linux")]

use brain_core::nodes::assertion_derivation::{AdmissionDisposition, AssertionId};
use brain_core::nodes::{
    AssertionKind, AssertionTimeBound as Bound, AssertionTimeBounds, EventInterval, Zone,
};
use brain_core::time::{TimePoint, TimePrecision, ZoneOffset};
use brain_metadata::{
    event_postings, event_time_postings, AssertionProjection, EventLookup, EventPostingStart,
    EventPostingTime, EventProjection, MetadataDb,
};
use brain_protocol::ops::assertion_read::AdmitReceiptView;
use brain_server::config;
use serde_json::{json, Value};

#[allow(dead_code)]
mod support_assertions;
mod support_derived;
#[allow(dead_code, unused_imports)]
mod support_extraction_provider;
mod support_harness;

use support_assertions::{
    assertions, candidate, declared_candidate, encode, entity_finding, literal, quote, settled,
    Script, SPACE,
};

const JAN_1_NANOS: i128 = 946_684_800_000_000_000;
const HOUR_NANOS: i128 = 3_600_000_000_000;

/// The start of a calendar day in UTC. A time that writes no offset takes
/// its reference time's zone, and a source with no said-at time is
/// referenced by its UTC ingestion time.
fn utc_day(year: i32, month: u8, day: u8) -> Bound {
    let (year, month, day) = (i64::from(year), i64::from(month), i64::from(day));
    let shifted = if month <= 2 { year - 1 } else { year };
    let era = shifted.div_euclid(400);
    let year_of_era = shifted - era * 400;
    let day_of_year = (153 * ((month + 9) % 12) + 2) / 5 + day - 1;
    let day_of_era = year_of_era * 365 + year_of_era / 4 - year_of_era / 100 + day_of_year;
    let days = era * 146_097 + day_of_era - 719_468;
    instant(i128::from(days) * 24 * HOUR_NANOS)
}

fn instant(nanos: i128) -> Bound {
    Bound::Known(TimePoint::Instant(nanos))
}

fn bounds(start: Bound, end: Bound) -> AssertionTimeBounds {
    AssertionTimeBounds::new(start, end).unwrap()
}

/// A time slot as the composer gives it; it labels "around January" as stated
/// only roughly.
fn time_slot(text: Option<&str>, value: Option<&str>, precision: &str, anchor: &str) -> Value {
    json!({"slot": "time", "value": {"time": {
        "text": text, "value": value, "precision": precision, "anchor": anchor,
        "approximate": text == Some("around January")
    }}})
}

fn open_row(source: &str, text: &str, time: Value) -> Value {
    let mut row = candidate(
        source,
        text.split_whitespace().next().unwrap(),
        AssertionKind::Event,
    );
    row["text"] = json!(text);
    row["circumstances"] = json!([time]);
    row
}

fn occurrence_time(txn: &redb::ReadTransaction, id: AssertionId) -> EventPostingTime {
    let (projected_id, packed) = AssertionProjection::Occurrence(id)
        .time_for_source(txn, id.memory_id(), |_| true)
        .unwrap()
        .expect("persisted occurrence posting");
    assert_eq!(projected_id, id);
    packed
}

#[tokio::test]
async fn time_anchor_resolves_cited_bounds() {
    const SOURCE: &str = concat!(
        "Élan arrived two days before January; departed within two days after January; ",
        "passed on the third day of January; stayed for the first two days of January; ",
        "rested for the last two days of January; waited until January; operated around January; ",
        "logged January 1 at +02:00; recorded January 1 in Europe/Paris.",
    );
    let jan = |day| utc_day(2000, 1, day);
    let feb = |day| utc_day(2000, 2, day);
    let cases = [
        (
            "arrived two days before January",
            "two days before January",
            "1999-12-30",
            "day",
            "two days before January 2000",
            TimePrecision::Day,
            bounds(utc_day(1999, 12, 30), utc_day(1999, 12, 31)),
        ),
        (
            "departed within two days after January",
            "within two days after January",
            "2000-02-01/2000-02-02",
            "unknown_within_range",
            "within two days after the end of January",
            TimePrecision::UnknownWithinRange,
            bounds(feb(1), feb(3)),
        ),
        (
            "passed on the third day of January",
            "on the third day of January",
            "2000-01-03",
            "day",
            "third day of January",
            TimePrecision::Day,
            bounds(jan(3), jan(4)),
        ),
        (
            "stayed for the first two days of January",
            "for the first two days of January",
            "2000-01-01/2000-01-02",
            "day",
            "starts with January and lasts two days",
            TimePrecision::Day,
            bounds(jan(1), jan(3)),
        ),
        (
            "rested for the last two days of January",
            "for the last two days of January",
            "2000-01-30/2000-01-31",
            "day",
            "ends with January after two days",
            TimePrecision::Day,
            bounds(jan(30), feb(1)),
        ),
        (
            "waited until January",
            "until January",
            "../1999-12-31",
            "day",
            "until the start of January",
            TimePrecision::Day,
            bounds(Bound::Open, jan(1)),
        ),
        (
            "operated around January",
            "around January",
            "2000-01~",
            "month",
            "January 2000 approximately",
            TimePrecision::Month,
            bounds(jan(1), feb(1)),
        ),
        (
            "logged January 1 at +02:00",
            "January 1 at +02:00",
            "2000-01-01T00:00:00+02:00/2000-01-01T23:59:59+02:00",
            "day",
            "local calendar day at +02:00",
            TimePrecision::Day,
            bounds(
                instant(JAN_1_NANOS - 2 * HOUR_NANOS),
                instant(JAN_1_NANOS + 22 * HOUR_NANOS),
            ),
        ),
        (
            "recorded January 1 in Europe/Paris",
            "January 1 in Europe/Paris",
            "2000-01-01",
            "day",
            "local calendar day in Europe/Paris",
            TimePrecision::Day,
            bounds(jan(1), jan(2)),
        ),
    ];
    let script = Script::new().await;
    script.set(SOURCE, &[], move |_| {
        cases
            .iter()
            .map(|&(fact, quote, value, precision, anchor, ..)| {
                open_row(
                    SOURCE,
                    fact,
                    time_slot(Some(quote), Some(value), precision, anchor),
                )
            })
            .collect()
    });
    let dir = tempfile::tempdir().unwrap();
    let (server, mut client, mut events) = script.start(dir.path()).await;
    let memory = encode(&mut client, SOURCE, None).await;
    let response = settled(&mut client, &mut events, memory).await;
    let rows = assertions(&response).assertions();
    assert_eq!(rows.len(), cases.len());
    server.stop().await;
    let (_, records) = support_derived::active_records(dir.path(), SPACE, None);
    let db = MetadataDb::open(records).unwrap();
    let txn = db.read_txn().unwrap();
    for (row, (fact, wording, value, _, anchor, precision, expected)) in rows.iter().zip(cases) {
        assert_eq!(row.text.as_ref(), fact);
        let time = row.time().expect("cited assertion time");
        assert_eq!(time.span, Some(quote(SOURCE, wording)));
        assert_eq!(time.text.as_deref(), Some(wording));
        assert_eq!(time.value.as_deref(), Some(value));
        assert_eq!(time.precision, precision);
        assert_eq!(
            time.explanation.as_ref().unwrap().anchor.as_deref(),
            Some(anchor)
        );
        assert!(time.anchor.is_none());
        let zone = if wording.contains("+02:00") {
            Zone::Offset(ZoneOffset::from_seconds(7_200).unwrap())
        } else {
            Zone::Offset(ZoneOffset::UTC)
        };
        assert_eq!(time.zone, zone);
        assert_eq!(time.approximate, wording == "around January");
        assert_eq!(
            time.validate().unwrap().resolve(|_| None),
            expected,
            "{fact}"
        );
        let posted = occurrence_time(&txn, row.assertion_id)
            .event_time()
            .unwrap()
            .unwrap();
        assert_eq!(posted.bounds, expected, "{fact}");
        assert_eq!(posted.precision, precision);
        assert_eq!(posted.span, time.span);
        assert_eq!(posted.approximate, time.approximate);
    }
}

#[tokio::test]
async fn time_anchor_keeps_unresolved_time() {
    const SOURCE: &str = concat!(
        "Élan moved the crate; schedule was unspecified; civil day set; the term had an unknown end; the plan had an open end; ",
        "during the schedule; after the missing target; after the other move; after the first move; ",
        "during the civil day; after the unknown end; after the open end; eons after the civil day; ",
        "on the dated day; after the dated day.",
    );
    let start = instant(JAN_1_NANOS);
    let end = instant(JAN_1_NANOS + 24 * HOUR_NANOS);
    let unresolved = bounds(Bound::Unresolved, Bound::Unresolved);
    let cases = [
        (
            "schedule was unspecified",
            None,
            None,
            "time unstated",
            unresolved,
        ),
        (
            "civil day set",
            Some("civil day"),
            Some("2000-01-01"),
            "stated civil date",
            bounds(start, end),
        ),
        (
            "the term had an unknown end",
            Some("unknown end"),
            Some("2000-01-01T00:00:00Z/"),
            "start known and end unknown",
            bounds(start, Bound::Unknown),
        ),
        (
            "the plan had an open end",
            Some("open end"),
            Some("2000-01-01T00:00:00Z/.."),
            "start known and end open",
            bounds(start, Bound::Open),
        ),
        (
            "during the schedule",
            Some("during the schedule"),
            None,
            "during an undated schedule",
            unresolved,
        ),
        (
            "after the missing target",
            Some("after the missing target"),
            None,
            "target date missing",
            unresolved,
        ),
        (
            "after the other move",
            Some("after the other move"),
            None,
            "moves depend on one another",
            unresolved,
        ),
        (
            "after the first move",
            Some("after the first move"),
            None,
            "moves depend on one another",
            unresolved,
        ),
        (
            "during the civil day",
            Some("during the civil day"),
            Some("2000-01-01"),
            "during the stated civil date",
            bounds(start, end),
        ),
        (
            "after the unknown end",
            Some("after the unknown end"),
            None,
            "one day after an unknown end",
            unresolved,
        ),
        (
            "after the open end",
            Some("after the open end"),
            None,
            "one day after an open end",
            unresolved,
        ),
        (
            "eons after the civil day",
            Some("eons after the civil day"),
            None,
            "offset has no supported date",
            unresolved,
        ),
        (
            "on the dated day",
            Some("on the dated day"),
            Some("2000-01-01T00:00:00Z/2000-01-01T23:59:59Z"),
            "both endpoints stated",
            bounds(start, end),
        ),
        (
            "after the dated day",
            Some("after the dated day"),
            Some("2000-01-02T00:00:00Z/.."),
            "after the stated day",
            bounds(end, Bound::Open),
        ),
    ];
    let script = Script::new().await;
    script.set(SOURCE, &[("Élan", "person")], move |prompt| {
        cases
            .iter()
            .enumerate()
            .map(|(index, &(fact, quote, value, anchor, _))| {
                let precision = if value.is_some() { "day" } else { "unknown" };
                let time = time_slot(quote, value, precision, anchor);
                if index < 4 {
                    return open_row(SOURCE, fact, time);
                }
                let mut event = declared_candidate(
                    prompt,
                    "assertions:move",
                    "moved",
                    AssertionKind::Event,
                    &[
                        ("mover", entity_finding(prompt, "Élan")),
                        ("movement", literal(SOURCE, "moved")),
                        ("patient", literal(SOURCE, "crate")),
                    ],
                );
                event["text"] = json!(fact);
                event["circumstances"] = json!([time]);
                event
            })
            .collect()
    });
    let dir = tempfile::tempdir().unwrap();
    let (server, mut client, mut events) = script.start(dir.path()).await;
    let memory = encode(&mut client, SOURCE, None).await;
    let response = settled(&mut client, &mut events, memory).await;
    assert!(response.artifact.record.as_ref().unwrap().ingested_at > 0);
    assert_eq!(response.artifact.record.as_ref().unwrap().created_at, None);
    let view = assertions(&response);
    let AdmitReceiptView::Completed { outcomes, .. } = &view.receipt.as_ref().unwrap().admit else {
        panic!("missing completed admission: {view:?}");
    };
    assert_eq!(view.assertions().len(), cases.len(), "{outcomes:?}");
    assert_eq!(outcomes.rows().len(), cases.len());
    server.stop().await;
    let (_, records) = support_derived::active_records(dir.path(), SPACE, None);
    let db = MetadataDb::open(records).unwrap();
    let txn = db.read_txn().unwrap();
    let page = event_postings(
        &txn,
        &EventLookup::Source(memory),
        EventProjection::Event,
        None,
        EventPostingStart::First,
        32,
    )
    .unwrap();
    assert!(page.complete);
    let postings = page.postings;
    assert_eq!(postings.len(), cases.len() - 4);
    for ((row, outcome), (fact, wording, value, anchor, expected)) in
        view.assertions().iter().zip(outcomes.rows()).zip(cases)
    {
        assert_eq!(
            outcome.disposition,
            AdmissionDisposition::Admitted(row.assertion_id)
        );
        assert_eq!(row.text.as_ref(), fact);
        let time = row.time().unwrap();
        assert_eq!(time.value.as_deref(), value);
        assert_eq!(time.text.as_deref(), wording);
        assert_eq!(
            time.span,
            wording.map(|text| {
                let relative = quote(fact, text);
                brain_core::time::Span::new(
                    row.span.start() + relative.start(),
                    row.span.start() + relative.end(),
                )
                .unwrap()
            })
        );
        assert_eq!(
            time.explanation.as_ref().unwrap().anchor.as_deref(),
            Some(anchor)
        );
        assert_eq!(
            time.validate().unwrap().resolve(|_| None),
            expected,
            "{fact}"
        );
        let occurrence = occurrence_time(&txn, row.assertion_id)
            .event_time()
            .unwrap()
            .unwrap();
        assert_eq!(occurrence.bounds, expected, "{fact}");
        let posting = postings.iter().find(|posting| {
            posting
                .assertion_time()
                .unwrap()
                .assertion_id(memory)
                .unwrap()
                == row.assertion_id
        });
        if row.assertion_id.ordinal() > 4 {
            let posting = posting.expect("declared event posting");
            assert!(!posting.allows_source_created_fallback(), "{fact}");
            assert_eq!(
                posting
                    .assertion_time()
                    .unwrap()
                    .event_time()
                    .unwrap()
                    .unwrap()
                    .bounds,
                expected
            );
        } else {
            assert!(posting.is_none());
        }
    }
    let window = EventInterval::new(0, u64::MAX).unwrap();
    let absolute = event_time_postings(&txn, EventProjection::Event, window, None, 32).unwrap();
    assert!(absolute.complete);
    let mut indexed: Vec<_> = absolute
        .postings
        .iter()
        .map(|row| {
            let packed = row.assertion_time().unwrap();
            (
                packed.assertion_id(memory).unwrap(),
                packed.event_time().unwrap().unwrap().bounds,
            )
        })
        .collect();
    indexed.sort_by_key(|(id, _)| *id);
    assert_eq!(
        indexed,
        [
            (view.assertions()[8].assertion_id, bounds(start, end)),
            (view.assertions()[12].assertion_id, bounds(start, end)),
            (view.assertions()[13].assertion_id, bounds(end, Bound::Open)),
        ]
    );
}
