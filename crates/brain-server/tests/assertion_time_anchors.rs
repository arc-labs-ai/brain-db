#![cfg(target_os = "linux")]

use brain_core::nodes::assertion_derivation::{
    AdmissionDiagnosticKind, AdmissionDisposition, AdmissionReason, AssertionId,
};
use brain_core::nodes::{
    AnchorRelation, AssertionKind, AssertionTimeBound as Bound, AssertionTimeBounds, EventInterval,
    Zone,
};
use brain_core::time::{CivilDateTime, TimePoint, TimePrecision, ZoneOffset};
use brain_metadata::{
    event_time_postings, AssertionProjection, EventPostingTime, EventProjection, MetadataDb,
};
use brain_protocol::ops::assertion_read::{
    AdmitReceiptView, AnchorOffsetView, AssertionTimeAnchorView, AssertionTimeView,
};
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
    source_events, Script, SPACE,
};

const JAN_1_NANOS: i128 = 946_684_800_000_000_000;
const HOUR_NANOS: i128 = 3_600_000_000_000;

fn civil(year: i32, month: u8, day: u8) -> Bound {
    Bound::Known(TimePoint::Civil(
        CivilDateTime::new(year, month, day, 0, 0, 0, 0).unwrap(),
    ))
}

fn instant(nanos: i128) -> Bound {
    Bound::Known(TimePoint::Instant(nanos))
}

fn bounds(start: Bound, end: Bound) -> AssertionTimeBounds {
    AssertionTimeBounds::new(start, end).unwrap()
}

fn time_slot(source: &str, text: &str, value: Option<&str>, precision: &str, zone: Value) -> Value {
    json!({"slot": "time", "value": {"time": {
        "text": text, "span": quote(source, text), "value": value, "precision": precision,
        "zone": zone, "approximate": false, "anchor": null
    }}})
}

fn relative_time(
    source: &str,
    text: &str,
    target: u32,
    relation: AnchorRelation,
    offset: Option<&AnchorOffsetView>,
) -> Value {
    let relation = match relation {
        AnchorRelation::Before => "before",
        AnchorRelation::After => "after",
        AnchorRelation::During => "during",
        AnchorRelation::Starts => "starts",
        AnchorRelation::Ends => "ends",
        AnchorRelation::Until => "until",
    };
    let mut slot = time_slot(source, text, None, "day", json!("floating"));
    slot["value"]["time"]["anchor"] =
        json!({"target": target, "relation": relation, "offset": offset});
    slot
}

fn open_row(source: &str, text: &str, kind: AssertionKind, time: Value) -> Value {
    let mut row = candidate(source, text.split_whitespace().next().unwrap(), kind);
    row["text"] = json!(text);
    row["span"] = json!(quote(source, text));
    row["circumstances"] = json!([time]);
    row
}

fn assert_citation(time: &AssertionTimeView, source: &str, text: &str, precision: TimePrecision) {
    let span = time.span.expect("original time span");
    assert_eq!(span, quote(source, text));
    assert_eq!(time.text.as_deref(), Some(span.slice(source).unwrap()));
    assert_eq!(time.precision, precision);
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
    use AnchorOffsetView::{AtMost, Exact};
    use AnchorRelation::{After, Before, During, Ends, Starts, Until};
    use AssertionKind::{Event, State};

    const SOURCE: &str = concat!(
        "Élan arrived two days before; departed within two days after; passed on the third day; ",
        "stayed for the first two days; rested for the last two days; waited until January; ",
        "operated around January; logged January 1 at +02:00; recorded January 1 in Europe/Paris.",
    );
    let jan = |day| civil(2000, 1, day);
    let feb = |day| civil(2000, 2, day);
    let cases = [
        (
            "arrived two days before",
            Event,
            Before,
            Some(Exact("P2D".into())),
            bounds(civil(1999, 12, 30), civil(1999, 12, 31)),
        ),
        (
            "departed within two days after",
            Event,
            After,
            Some(AtMost("P2D".into())),
            bounds(feb(1), feb(3)),
        ),
        (
            "passed on the third day",
            Event,
            During,
            Some(Exact("P2D".into())),
            bounds(jan(3), jan(4)),
        ),
        (
            "stayed for the first two days",
            State,
            Starts,
            Some(Exact("P2D".into())),
            bounds(jan(1), jan(3)),
        ),
        (
            "rested for the last two days",
            State,
            Ends,
            Some(Exact("P2D".into())),
            bounds(jan(30), feb(1)),
        ),
        (
            "waited until January",
            State,
            Until,
            None,
            bounds(Bound::Open, jan(1)),
        ),
    ];
    let target = 7;
    let script = Script::new().await;
    let scripted_cases = cases.clone();
    script.set(SOURCE, &[], move |_| {
        let mut rows: Vec<_> = scripted_cases
            .iter()
            .map(|(text, kind, relation, offset, _)| {
                let time = relative_time(SOURCE, text, target, *relation, offset.as_ref());
                open_row(SOURCE, text, *kind, time)
            })
            .collect();
        rows.extend([
            open_row(
                SOURCE,
                "operated around January",
                State,
                time_slot(
                    SOURCE,
                    "around January",
                    Some("2000-01~"),
                    "month",
                    json!("floating"),
                ),
            ),
            open_row(
                SOURCE,
                "logged January 1 at +02:00",
                Event,
                time_slot(
                    SOURCE,
                    "January 1 at +02:00",
                    Some("2000-01-01"),
                    "day",
                    json!({"offset": "+02:00"}),
                ),
            ),
            open_row(
                SOURCE,
                "recorded January 1 in Europe/Paris",
                Event,
                time_slot(
                    SOURCE,
                    "January 1 in Europe/Paris",
                    Some("2000-01-01"),
                    "day",
                    json!({"iana": "Europe/Paris"}),
                ),
            ),
        ]);
        rows
    });

    let dir = tempfile::tempdir().unwrap();
    let (server, mut client, mut events) = script.start(dir.path()).await;
    let memory = encode(&mut client, SOURCE, None).await;
    let response = settled(&mut client, &mut events, memory).await;
    let rows = assertions(&response).assertions();
    assert_eq!(rows.len(), 9);
    server.stop().await;
    let (_, records) = support_derived::active_records(dir.path(), SPACE, None);
    let db = MetadataDb::open(records).unwrap();
    let txn = db.read_txn().unwrap();

    let [month, offset_day, iana_day] = &rows[cases.len()..] else {
        panic!("missing zoned anchor fixtures: {rows:?}");
    };
    assert_eq!(month.assertion_id.ordinal(), target);
    let month_bounds = bounds(jan(1), feb(1));
    for (row, text, value, precision, zone, approximate, expected) in [
        (
            month,
            "around January",
            "2000-01~",
            TimePrecision::Month,
            Zone::Floating,
            true,
            month_bounds,
        ),
        (
            offset_day,
            "January 1 at +02:00",
            "2000-01-01",
            TimePrecision::Day,
            Zone::Offset(ZoneOffset::from_seconds(7_200).unwrap()),
            false,
            bounds(
                instant(JAN_1_NANOS - 2 * HOUR_NANOS),
                instant(JAN_1_NANOS + 22 * HOUR_NANOS),
            ),
        ),
        (
            iana_day,
            "January 1 in Europe/Paris",
            "2000-01-01",
            TimePrecision::Day,
            Zone::Iana("Europe/Paris".into()),
            false,
            bounds(jan(1), jan(2)),
        ),
    ] {
        let time = row.time().expect("cited assertion time");
        assert_citation(time, SOURCE, text, precision);
        assert_eq!(time.value.as_deref(), Some(value));
        assert_eq!(time.zone, zone);
        assert_eq!(time.approximate, approximate);
        assert!(time.anchor.is_none());
        assert_eq!(time.validate().unwrap().resolve(|_| None), expected);
        let posted = occurrence_time(&txn, row.assertion_id)
            .event_time()
            .unwrap()
            .unwrap();
        assert_eq!(posted.bounds, expected);
        assert_eq!(posted.approximate, approximate);
    }

    for (row, (text, kind, relation, offset, expected)) in rows.iter().zip(cases) {
        assert_eq!(row.kind, kind);
        let time = row.time().expect("time on the event or state assertion");
        assert_citation(time, SOURCE, text, TimePrecision::Day);
        assert_eq!(time.value, None);
        assert_eq!(time.zone, Zone::Floating);
        assert_eq!(
            time.anchor,
            Some(AssertionTimeAnchorView {
                target: month.assertion_id,
                relation,
                offset,
            })
        );
        assert_eq!(
            time.validate()
                .unwrap()
                .resolve(|id| (id == month.assertion_id).then_some(month_bounds)),
            expected,
            "{text}"
        );
        let posted = occurrence_time(&txn, row.assertion_id)
            .event_time()
            .unwrap()
            .unwrap();
        assert_eq!(posted.bounds, expected, "{text}");
        assert_eq!(posted.precision, TimePrecision::Day);
        assert_eq!(posted.span, time.span);
        assert_eq!(posted.anchor, Some((target, relation)));
    }
}

#[tokio::test]
async fn time_anchor_keeps_unresolved_time() {
    use AnchorRelation::{After, During};
    use AssertionKind::{Event, State};

    const SOURCE: &str = concat!(
        "Élan moved the crate; schedule unspecified; civil day; unknown end; open end; ",
        "during the schedule; after the missing target; after the other move; after the first move; ",
        "during the civil day; after the unknown end; after the open end; eons after the civil day; ",
        "on the dated day; after the dated day.",
    );
    let exact = AnchorOffsetView::Exact("P1D".into());
    let overflow = AnchorOffsetView::Exact("P2147483647Y".into());
    let script = Script::new().await;
    script.set(SOURCE, &[("Élan", "person")], move |prompt| {
        let mut undated = candidate(SOURCE, "schedule", State);
        undated["text"] = json!("schedule unspecified");
        undated["span"] = json!(quote(SOURCE, "schedule unspecified"));
        let mut rows = vec![undated];
        for (text, value, zone) in [
            ("civil day", "2000-01-01", json!("floating")),
            ("unknown end", "2000-01-01/", json!({"offset": "+00:00"})),
            ("open end", "2000-01-01/..", json!({"offset": "+00:00"})),
        ] {
            rows.push(open_row(
                SOURCE,
                text,
                State,
                time_slot(SOURCE, text, Some(value), "day", zone),
            ));
        }
        let mut event = |text, time| {
            let mut row = declared_candidate(
                prompt,
                "assertions:move",
                "moved",
                Event,
                &[
                    ("mover", entity_finding(prompt, "Élan")),
                    ("movement", literal(SOURCE, "moved")),
                    ("patient", literal(SOURCE, "crate")),
                ],
            );
            row["text"] = json!(text);
            row["span"] = json!(quote(SOURCE, text));
            row["circumstances"] = json!([time]);
            rows.push(row);
        };
        for (text, target, relation, offset) in [
            ("during the schedule", 1, During, None),
            ("after the missing target", 99, After, None),
            ("after the other move", 8, After, None),
            ("after the first move", 7, After, None),
            ("during the civil day", 2, During, None),
            ("after the unknown end", 3, After, Some(&exact)),
            ("after the open end", 4, After, Some(&exact)),
            ("eons after the civil day", 2, After, Some(&overflow)),
        ] {
            event(text, relative_time(SOURCE, text, target, relation, offset));
        }
        event(
            "on the dated day",
            time_slot(
                SOURCE,
                "on the dated day",
                Some("2000-01-01"),
                "day",
                json!({"offset": "+00:00"}),
            ),
        );
        event(
            "after the dated day",
            relative_time(SOURCE, "after the dated day", 13, After, None),
        );
        rows
    });

    let dir = tempfile::tempdir().unwrap();
    let (server, mut client, mut events) = script.start(dir.path()).await;
    let memory = encode(&mut client, SOURCE, None).await;
    let response = settled(&mut client, &mut events, memory).await;
    let record = response.artifact.record.as_ref().unwrap();
    assert!(record.ingested_at > 0);
    assert_eq!(record.created_at, None);
    let view = assertions(&response);
    let AdmitReceiptView::Completed {
        outcomes,
        diagnostics,
        ..
    } = &view.receipt.as_ref().unwrap().admit
    else {
        panic!("missing completed admission: {view:?}");
    };
    let row = |ordinal| {
        view.assertions()
            .iter()
            .find(|row| row.assertion_id.ordinal() == ordinal)
    };
    let key = row(1).unwrap().assertion_id.key();
    assert!(row(1).unwrap().time().is_none());
    assert_eq!(outcomes.rows().len(), 14);
    for (ordinal, reason) in [
        (6, AdmissionReason::InvalidTimeAnchor),
        (7, AdmissionReason::CyclicReference),
        (8, AdmissionReason::CyclicReference),
    ] {
        assert!(row(ordinal).is_none());
        assert!(
            outcomes
                .rows()
                .iter()
                .any(|outcome| outcome.ordinal == ordinal
                    && outcome.disposition == AdmissionDisposition::Dropped(reason)),
            "{outcomes:?}"
        );
    }

    server.stop().await;
    let (_, records) = support_derived::active_records(dir.path(), SPACE, None);
    let db = MetadataDb::open(records).unwrap();
    let txn = db.read_txn().unwrap();
    let start = instant(JAN_1_NANOS);
    let end = instant(JAN_1_NANOS + 24 * HOUR_NANOS);
    for (ordinal, expected) in [
        (3, bounds(start, Bound::Unknown)),
        (4, bounds(start, Bound::Open)),
    ] {
        let time = row(ordinal).unwrap().time().unwrap().validate().unwrap();
        assert_eq!(time.resolve(|_| None), expected);
        let posted = occurrence_time(&txn, key.assertion_id(ordinal))
            .event_time()
            .unwrap()
            .unwrap();
        assert_eq!(posted.bounds, expected);
    }

    let unresolved = bounds(Bound::Unresolved, Bound::Unresolved);
    let postings = source_events(&txn, memory);
    assert_eq!(postings.len(), 7);
    for (ordinal, target, text, expected) in [
        (5, 1, "during the schedule", unresolved),
        (
            9,
            2,
            "during the civil day",
            bounds(civil(2000, 1, 1), civil(2000, 1, 2)),
        ),
        (
            10,
            3,
            "after the unknown end",
            bounds(Bound::Unknown, Bound::Unknown),
        ),
        (11, 4, "after the open end", unresolved),
        (12, 2, "eons after the civil day", unresolved),
        (14, 13, "after the dated day", bounds(end, Bound::Open)),
    ] {
        let assertion = row(ordinal).unwrap();
        let time = assertion.time().expect("retained cited time");
        assert_citation(time, SOURCE, text, TimePrecision::Day);
        assert_eq!(time.value, None);
        assert_eq!(
            time.anchor.as_ref().unwrap().target,
            key.assertion_id(target)
        );
        assert!(outcomes
            .rows()
            .iter()
            .any(|outcome| outcome.ordinal == ordinal
                && outcome.disposition == AdmissionDisposition::Admitted(assertion.assertion_id)));
        let posting = postings
            .iter()
            .find(|posting| {
                posting
                    .assertion_time()
                    .unwrap()
                    .assertion_id(memory)
                    .unwrap()
                    == assertion.assertion_id
            })
            .unwrap();
        assert!(!posting.allows_source_created_fallback(), "{text}");
        assert_eq!(
            posting
                .assertion_time()
                .unwrap()
                .event_time()
                .unwrap()
                .unwrap()
                .bounds,
            expected,
            "{text}"
        );
    }
    let unresolved_ordinals: Vec<_> = diagnostics
        .rows()
        .iter()
        .filter(|row| row.0.kind == AdmissionDiagnosticKind::UnresolvedTimeAnchor)
        .map(|row| row.0.ordinal)
        .collect();
    assert_eq!(unresolved_ordinals, [5, 10, 11, 12]);

    let window = EventInterval::new(0, u64::MAX).unwrap();
    let absolute = event_time_postings(&txn, EventProjection::Event, window, None, 32).unwrap();
    assert!(absolute.complete);
    let [control] = absolute.postings.as_slice() else {
        panic!("only the explicitly dated event belongs in the absolute time index: {absolute:?}");
    };
    let packed = control.assertion_time().unwrap();
    assert_eq!(packed.assertion_id(memory).unwrap(), key.assertion_id(13));
    assert_eq!(
        packed.event_time().unwrap().unwrap().bounds,
        bounds(start, end)
    );
}
