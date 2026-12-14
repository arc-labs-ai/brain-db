#![cfg(target_os = "linux")]

use std::time::Duration;

use brain_core::nodes::assertion::{FactType, Modality};
use brain_core::nodes::assertion_derivation::{
    AdmissionDisposition, AdmissionReason, ComposeDisposition, ComposeReason, DowngradeReason,
    TimeRejectionPath,
};
use brain_core::nodes::source_context::SourceIdentity;
use brain_core::nodes::{
    AssertionKind, AssertionTimeBound, AssertionTimeBounds, Attachment, AudienceMember, Citation,
    CreatedAt, PredicateResolution, Recurrence, Source, SourceContext, SourceContextParts,
    StructuralSlot, Zone,
};
use brain_core::time::{
    Alignment, CivilDateTime, Direction, RelativeAnchor, Season, SourceTime, Span, TimePoint,
    TimePrecision, TimeUnit,
};
use brain_core::MemoryId;
use brain_protocol::ops::assertion_read::{
    AdmitReceiptView, AssertionFillerView, AssertionInspectRow, AssertionValueView,
    ComposeReceiptView, DetectReceiptView,
};
use serde_json::{json, Value};

use brain_server::config;
#[allow(dead_code, unused_imports)]
mod support_304;
mod support_assertions;
mod support_derived;
mod support_harness;

use support_assertions::{
    assert_hidden, assertions, candidate, citation, declared_candidate, encode, encode_ack,
    finding, inspect, literal, quote, relations_from, settled, wait_for_inspect, Script, SPACE,
};
use support_derived::Space;

const D29: &str = "Wow Joanna, that must have been so exciting! It's incredible when you get those moments of joy. Anyway, I took my turtles to the beach in Tampa yesterday! They always bring me peace in the craziness of life.";
const SIBLING: Space = Space::new(SPACE.namespace, "sibling");

fn date(year: i32, month: u8, day: u8, hour: u8, minute: u8) -> CivilDateTime {
    CivilDateTime::new(year, month, day, hour, minute, 0, 0).unwrap()
}

fn source(
    said_at: Option<SourceTime>,
    speaker: Option<&str>,
    listener: Option<&str>,
) -> SourceContext {
    let identity = |name: &str| SourceIdentity::new(name.into()).unwrap();
    let created_at = said_at.map(|time| {
        match time {
            SourceTime::Civil { dt, precision } => {
                CreatedAt::new(TimePoint::Civil(dt), precision, None)
            }
            SourceTime::Instant {
                nanos,
                precision,
                zone,
            } => CreatedAt::new(TimePoint::Instant(nanos), precision, zone.map(Zone::Offset)),
        }
        .unwrap()
    });
    SourceContext::new(
        SourceContextParts {
            created_at,
            creator: speaker.map(identity),
            submitter: None,
            audience: listener
                .map(identity)
                .into_iter()
                .map(|agent| AudienceMember {
                    agent,
                    primary: true,
                })
                .collect(),
            source: Some(Source {
                id: Some("source-document".into()),
                title: Some("Quartz ledger".into()),
                part_of: None,
            }),
            attachments: vec![Attachment {
                text: "Vermilion photograph".into(),
                media_type: "image/png".into(),
            }],
            lang: None,
            region: None,
            segments: Vec::new(),
        },
        D29,
    )
    .unwrap()
}

fn d29_source() -> SourceContext {
    source(
        Some(SourceTime::Civil {
            dt: date(2022, 11, 11, 0, 6),
            precision: TimePrecision::Minute,
        }),
        Some("Nate"),
        Some("Joanna"),
    )
}

fn relative(text: &str, surface: &str, align: Alignment) -> Value {
    json!({"relative": {
        "anchor": RelativeAnchor::SaidAt,
        "offset": 1, "unit": TimeUnit::Day, "align": align,
        "direction": Direction::Past, "span": "point", "approximate": false,
        "use_as": "event", "quote": citation(text, surface)
    }})
}

fn movement(prompt: &Value) -> Value {
    let mut row = declared_candidate(
        prompt,
        "assertions:move",
        "took",
        FactType::Event,
        &[
            ("mover", json!({"source_role": "speaker"})),
            ("movement", literal(D29, "took")),
            ("patient", finding(prompt, "turtles")),
            ("destination", finding(prompt, "beach")),
        ],
    );
    row["evidence"] = json!([citation(
        D29,
        "I took my turtles to the beach in Tampa yesterday"
    )]);
    let mut time = relative(D29, "yesterday", Alignment::None);
    time["relative"]["quote"] = finding(prompt, "yesterday");
    row["times"] = json!([time]);
    row
}

fn relationship(
    prompt: &Value,
    predicate: &str,
    surface: &str,
    endpoints: &[(&str, &str); 2],
) -> Value {
    let bindings = endpoints.map(|(role, surface)| (role, finding(prompt, surface)));
    declared_candidate(
        prompt,
        predicate,
        surface,
        FactType::Relationship,
        &bindings,
    )
}

fn ownership(prompt: &Value) -> Value {
    declared_candidate(
        prompt,
        "assertions:owns",
        "my",
        FactType::Relationship,
        &[
            ("holding", finding(prompt, "turtles")),
            ("owner", json!({"source_role": "speaker"})),
        ],
    )
}

fn d29_detections() -> [(&'static str, &'static str); 4] {
    [
        ("turtles", "animal"),
        ("beach", "place"),
        ("Tampa", "place"),
        ("yesterday", "time_expression"),
    ]
}

#[tokio::test]
async fn live_turn_angles_bind_to_schema_findings_and_source_roles() {
    const ADDRESSED: &str = "You moved the crate.";
    let script = Script::new().await;
    let detections = [
        ("Joanna", "person"),
        ("peace", "state"),
        ("in the craziness of life", "condition"),
    ];
    let detections: Vec<_> = d29_detections().into_iter().chain(detections).collect();
    script.set(D29, &detections, |prompt| {
        let mut event = movement(prompt);
        event["roles"][2]["value"] = json!({
            "literal": {"citation": finding(prompt, "turtles"), "value": "text"}
        });
        event["roles"][3]["value"] = literal(D29, "beach");
        let mut state = declared_candidate(
            prompt,
            "assertions:affect",
            "bring",
            FactType::State,
            &[
                ("cause", finding(prompt, "turtles")),
                ("effect", literal(D29, "peace")),
                ("experiencer", json!({"source_role": "speaker"})),
                ("condition", literal(D29, "in the craziness of life")),
            ],
        );
        state["evidence"] = json!([citation(
            D29,
            "They always bring me peace in the craziness of life"
        )]);
        state["modality"] = json!(Modality::Habitual);
        let mut possession = ownership(prompt);
        possession["evidence"] = json!([citation(D29, "my turtles")]);
        vec![
            event,
            state,
            possession,
            relationship(
                prompt,
                "assertions:located_in",
                "beach in Tampa",
                &[("site", "beach"), ("enclosure", "Tampa")],
            ),
        ]
    });
    script.set(ADDRESSED, &[("crate", "item")], |prompt| {
        vec![declared_candidate(
            prompt,
            "assertions:move",
            "moved",
            FactType::Event,
            &[
                ("mover", json!({"source_role": "listener"})),
                ("movement", literal(ADDRESSED, "moved")),
                ("patient", finding(prompt, "crate")),
            ],
        )]
    });

    let dir = tempfile::tempdir().unwrap();
    let (server, mut client, mut events) = script.start(dir.path()).await;
    let memory = encode(&mut client, D29, Some(d29_source())).await;
    let inspected = settled(&mut client, &mut events, memory).await;
    let view = assertions(&inspected);
    let [event, state, possession, containment] = view.assertions() else {
        panic!("{view:?}");
    };
    let nate = client.extracted_entity(SPACE, "Nate").await.0;
    let joanna = client.extracted_entity(SPACE, "Joanna").await.0;
    let turtles = client.extracted_entity(SPACE, "turtles").await.0;
    let beach = client.extracted_entity(SPACE, "beach").await.0;
    let tampa = client.extracted_entity(SPACE, "Tampa").await.0;
    for row in [event, state, possession, containment] {
        assert!(is_declared(row));
    }
    assert_entity(&event.roles()[0], nate, Citation::Creator);
    assert!(event.roles().iter().any(|role| role.value
        == AssertionValueView::Literal("took".into())
        && role.citation == Citation::Span(quote(D29, "took"))));
    for (id, text) in [(turtles, "turtles"), (beach, "beach")] {
        let field = event
            .roles()
            .iter()
            .chain(event.circumstances())
            .find(|role| role.citation == Citation::Span(quote(D29, text)))
            .unwrap();
        assert_entity(field, id, Citation::Span(quote(D29, text)));
    }
    let time = event.time().expect("cited event time");
    assert_eq!(time.precision, TimePrecision::Day);
    assert_eq!(time.span, Some(quote(D29, "yesterday")));
    assert_eq!(
        time.validate().unwrap().resolve(|_| None).start(),
        AssertionTimeBound::Known(TimePoint::Civil(date(2022, 11, 10, 0, 0)))
    );
    assert_eq!(state.recurrence, Recurrence::Recurring);
    assert!(state.roles().iter().any(|role| role.citation == Citation::Creator
        && matches!(role.value, AssertionValueView::Entity { id, .. } if id.to_bytes() == nate)));
    for (from, key, to) in [
        (nate, "assertions:owns", turtles),
        (beach, "assertions:located_in", tampa),
    ] {
        let edges = relations_from(&mut client, from, key).await;
        assert_eq!(edges.len(), 1);
        assert_eq!((edges[0].from_entity, edges[0].to_entity), (from, to));
    }
    let receipt = view.receipt.as_ref().unwrap();
    let (DetectReceiptView::Completed { findings }, ComposeReceiptView::Completed { unused, .. }) =
        (&receipt.detect, &receipt.compose)
    else {
        panic!("{receipt:?}");
    };
    let uncited = findings
        .rows()
        .iter()
        .find(|row| row.span == quote(D29, "Joanna"))
        .unwrap();
    assert!(unused.rows().contains(&uncited.id));

    let listener_context = source(None, Some("Nate"), Some("Lena"));
    let memory = encode(&mut client, ADDRESSED, Some(listener_context)).await;
    let inspected = settled(&mut client, &mut events, memory).await;
    let [addressed] = assertions(&inspected).assertions() else {
        panic!("{inspected:?}");
    };
    let lena = client.extracted_entity(SPACE, "Lena").await.0;
    assert_ne!(lena, joanna);
    assert_entity(&addressed.roles()[0], lena, Citation::PrimaryAudience);
    assert_eq!(script.calls(), 2);
    server.stop().await;
}

#[tokio::test]
async fn fresh_space_encode_settles_when_composition_outlasts_the_cycle() {
    let script = Script::with_compose_delay(Duration::from_secs(6)).await;
    script.set(D29, &d29_detections(), |prompt| vec![movement(prompt)]);
    let dir = tempfile::tempdir().unwrap();
    let (server, mut client, mut events) = script.start(dir.path()).await;

    let ack = encode_ack(&mut client, D29, Some(d29_source())).await;
    events.wait_for_settlement(ack.lsn).await;
    let inspected = inspect(&mut client, MemoryId::from_raw(ack.memory_id)).await;

    assert_eq!(assertions(&inspected).assertions().len(), 1);
    assert!(assertions(&inspected).receipt.is_some());
    assert_eq!(script.calls(), 1);
    server.stop().await;
}

#[tokio::test]
async fn assertion_times_anchor_on_said_at() {
    let script = Script::new().await;
    script.set(D29, &d29_detections(), |prompt| vec![movement(prompt)]);
    let dir = tempfile::tempdir().unwrap();
    let (server, mut client, mut events) = script.start(dir.path()).await;
    let context = d29_source();
    let memory = encode(&mut client, D29, Some(context.clone())).await;
    let inspected = settled(&mut client, &mut events, memory).await;
    let record = inspected.artifact.record.as_ref().unwrap();
    assert_eq!(record.created_at, context.created_at().map(Into::into));
    assert!(record.ingested_at > 0);
    let [row] = assertions(&inspected).assertions() else {
        panic!("{inspected:?}")
    };
    let interval = AssertionTimeBounds::new(
        AssertionTimeBound::Known(TimePoint::Civil(date(2022, 11, 10, 0, 0))),
        AssertionTimeBound::Known(TimePoint::Civil(date(2022, 11, 11, 0, 0))),
    )
    .unwrap();
    let time = row.time().expect("cited event time");
    assert_eq!(time.validate().unwrap().resolve(|_| None), interval);
    assert_eq!(time.span, Some(quote(D29, "yesterday")));
    assert_eq!(time.precision, TimePrecision::Day);
    assert!(!time.approximate);
    let receipt = assertions(&inspected).receipt.as_ref().unwrap();
    let DetectReceiptView::Completed { findings } = &receipt.detect else {
        panic!("expected completed detection");
    };
    let time_finding = findings
        .rows()
        .iter()
        .find(|finding| finding.span == quote(D29, "yesterday"))
        .unwrap();
    assert_eq!(time_finding.label, 17);
    let ComposeReceiptView::Completed {
        used,
        unused,
        outcomes,
    } = &receipt.compose
    else {
        panic!("expected completed composition");
    };
    assert_eq!(used.rows(), &[0, 1, time_finding.id]);
    assert_eq!(unused.rows(), &[2]);
    assert_eq!(outcomes.rows()[0].outcome, ComposeDisposition::Decoded);
    let AdmitReceiptView::Completed { outcomes, .. } = &receipt.admit else {
        panic!("expected completed admission");
    };
    assert_eq!(
        outcomes.rows()[0].disposition,
        AdmissionDisposition::Admitted(row.assertion_id)
    );
    let event_memory = memory;
    let event_assertion = row.assertion_id;

    const UNKNOWN: &str = "Élan moved last spring without a timestamp.";
    script.set(UNKNOWN, &[], |_| {
        let plain = candidate(UNKNOWN, "moved", FactType::Event);
        let mut anchored = plain.clone();
        anchored["times"] = json!([relative(UNKNOWN, "last spring", Alignment::None)]);
        let mut unsupported = plain.clone();
        unsupported["times"] = json!([{"absolute": {
            "value": {"instant": i128::MAX.to_string()},
            "precision": TimePrecision::Nanos, "use_as": "event", "quote": citation(UNKNOWN, "last spring")
        }}]);
        let mut ambiguous = plain.clone();
        ambiguous["times"] = json!([{
            "relative": {
                "anchor": RelativeAnchor::SaidAt, "offset": 1, "unit": TimeUnit::Year,
                "align": Alignment::Season(Season::Spring), "direction": Direction::Past,
                "span": "point", "approximate": false,
                "use_as": "event", "quote": citation(UNKNOWN, "last spring")
            }
        }]);
        let mut bad_span = plain.clone();
        bad_span["evidence"] = json!([{"span": Span::new(1, 3).unwrap()}]);
        vec![plain, anchored, ambiguous, bad_span, unsupported]
    });
    let memory = encode(&mut client, UNKNOWN, None).await;
    let inspected = settled(&mut client, &mut events, memory).await;
    let rows = assertions(&inspected);
    assert!(inspected.artifact.record.as_ref().unwrap().ingested_at > 0);
    assert_eq!(inspected.artifact.record.as_ref().unwrap().created_at, None);
    assert!(rows.assertions()[0].time().is_none());
    assert_unresolved_time(&rows.assertions()[1]);
    let AdmitReceiptView::Completed { outcomes, .. } = &rows.receipt.as_ref().unwrap().admit else {
        panic!("admission receipt missing");
    };
    let unsupported = rows
        .assertions()
        .iter()
        .find(|row| row.assertion_id.ordinal() == 4)
        .unwrap();
    assert_unresolved_time(unsupported);
    assert_eq!(outcomes.rows()[3].ordinal, 3);
    assert_eq!(
        outcomes.rows()[3].disposition,
        AdmissionDisposition::Dropped(AdmissionReason::InvalidCitation)
    );

    let anchor = source(
        Some(SourceTime::Civil {
            dt: date(2025, 6, 1, 12, 0),
            precision: TimePrecision::Minute,
        }),
        None,
        None,
    );
    let memory = encode(&mut client, UNKNOWN, Some(anchor)).await;
    let inspected = settled(&mut client, &mut events, memory).await;
    let row = assertions(&inspected)
        .assertions()
        .iter()
        .find(|row| row.assertion_id.ordinal() == 2)
        .unwrap();
    assert_unresolved_time(row);
    server.stop().await;
    let (_, records) = support_derived::active_records(dir.path(), SPACE, None);
    let db = brain_metadata::MetadataDb::open(records).unwrap();
    let txn = db.read_txn().unwrap();
    let postings = support_assertions::source_events(&txn, event_memory);
    let [posting] = postings.as_slice() else {
        panic!("{postings:?}")
    };
    let packed = posting.assertion_time().unwrap();
    assert_eq!(packed.assertion_id(event_memory).unwrap(), event_assertion);
    assert_eq!(packed.event_time().unwrap().unwrap().bounds, interval);
    assert_eq!(posting.created_at_unix_nanos(), None);
    assert!(posting.recorded_at_unix_nanos() >= record.ingested_at);
}

#[tokio::test]
async fn every_candidate_is_admitted_or_receipted() {
    const TEXT: &str = "Élan moved yesterday under the awning.";
    let script = Script::new().await;
    script.set(
        TEXT,
        &[("yesterday", "time_expression"), ("awning", "place")],
        |prompt| {
            let mut good = candidate(TEXT, "moved", FactType::Event);
            good["times"] = json!([{"unknown": {"quote": finding(prompt, "yesterday")}}]);
            let mut malformed = good.clone();
            malformed["times"] = json!([{"relative": {"quote": citation(TEXT, "yesterday")}}]);
            let mut bad_ref = good.clone();
            bad_ref["evidence"] = json!([{"span_id": 999}]);
            let mut duplicate_role = good.clone();
            duplicate_role["roles"] = json!([
                {"role": 0, "value": literal(TEXT, "awning")},
                {"role": 0, "value": literal(TEXT, "awning")}
            ]);
            vec![good, malformed, bad_ref, duplicate_role, json!(false)]
        },
    );
    let dir = tempfile::tempdir().unwrap();
    let (server, mut client, mut events) = script.start(dir.path()).await;
    let memory = encode(&mut client, TEXT, None).await;
    let inspected = settled(&mut client, &mut events, memory).await;
    let view = assertions(&inspected);
    assert_eq!(view.total_assertions(), 1);
    let receipt = view.receipt.as_ref().unwrap();
    let DetectReceiptView::Completed { findings } = &receipt.detect else {
        panic!("{receipt:?}")
    };
    let ComposeReceiptView::Completed {
        used,
        unused,
        outcomes,
    } = &receipt.compose
    else {
        panic!("{receipt:?}")
    };
    assert_eq!(
        findings
            .rows()
            .iter()
            .map(|row| row.span.slice(TEXT).unwrap())
            .collect::<Vec<_>>(),
        ["yesterday", "awning"]
    );
    assert_eq!(used.rows(), &[findings.rows()[0].id]);
    assert_eq!(unused.rows(), &[findings.rows()[1].id]);
    assert_eq!(
        outcomes
            .rows()
            .iter()
            .map(|row| (row.ordinal, row.outcome))
            .collect::<Vec<_>>(),
        [
            (0, ComposeDisposition::Decoded),
            (
                1,
                ComposeDisposition::Rejected(ComposeReason::MalformedTime)
            ),
            (2, ComposeDisposition::Decoded),
            (
                3,
                ComposeDisposition::Rejected(ComposeReason::MalformedCandidate)
            ),
            (
                4,
                ComposeDisposition::Rejected(ComposeReason::MalformedCandidate)
            ),
        ]
    );
    assert_eq!(
        outcomes.rows()[1].time_path,
        Some(TimeRejectionPath::for_field("anchor.target"))
    );
    assert!(outcomes.rows()[0].time_path.is_none());
    let AdmitReceiptView::Completed {
        outcomes,
        downgrades,
        ..
    } = &receipt.admit
    else {
        panic!("{receipt:?}")
    };
    assert_eq!(
        outcomes
            .rows()
            .iter()
            .map(|row| (row.ordinal, row.disposition))
            .collect::<Vec<_>>(),
        [
            (
                0,
                AdmissionDisposition::Admitted(view.assertions()[0].assertion_id)
            ),
            (
                1,
                AdmissionDisposition::Dropped(AdmissionReason::ComposeRejected(
                    ComposeReason::MalformedTime
                ))
            ),
            (
                2,
                AdmissionDisposition::Dropped(AdmissionReason::InvalidCitation)
            ),
            (
                3,
                AdmissionDisposition::Dropped(AdmissionReason::ComposeRejected(
                    ComposeReason::MalformedCandidate
                ))
            ),
            (
                4,
                AdmissionDisposition::Dropped(AdmissionReason::ComposeRejected(
                    ComposeReason::MalformedCandidate
                ))
            ),
        ]
    );
    assert!(downgrades.rows().is_empty());
    server.stop().await;
}

#[tokio::test]
async fn literals_never_become_entities() {
    let script = Script::new().await;
    script.set(
        D29,
        &[
            ("turtles", "animal"),
            ("peace", "state"),
            ("in the craziness of life", "condition"),
        ],
        |prompt| {
            vec![declared_candidate(
                prompt,
                "assertions:affect",
                "bring",
                FactType::State,
                &[
                    ("cause", finding(prompt, "turtles")),
                    ("effect", finding(prompt, "peace")),
                    ("experiencer", json!({"source_role": "speaker"})),
                    ("condition", literal(D29, "in the craziness of life")),
                ],
            )]
        },
    );
    let dir = tempfile::tempdir().unwrap();
    let (server, mut client, mut events) = script.start(dir.path()).await;
    let memory = encode(&mut client, D29, Some(d29_source())).await;
    let inspected = settled(&mut client, &mut events, memory).await;
    let view = assertions(&inspected);
    let [row] = view.assertions() else {
        panic!("{view:?}")
    };
    assert!(matches!(
        row.roles()[0].value,
        AssertionValueView::Entity { .. }
    ));
    let literal_slots = row
        .roles()
        .iter()
        .chain(row.circumstances())
        .filter_map(|slot| match (&slot.value, slot.citation) {
            (AssertionValueView::Literal(_), Citation::Span(span)) => {
                Some(span.slice(D29).unwrap())
            }
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(literal_slots, ["peace", "in the craziness of life"]);
    let AdmitReceiptView::Completed { downgrades, .. } = &view.receipt.as_ref().unwrap().admit
    else {
        panic!("admission receipt missing");
    };
    assert_eq!(downgrades.rows().len(), 1);
    assert_eq!(downgrades.rows()[0].filler, 1);
    assert_eq!(
        downgrades.rows()[0].reason,
        DowngradeReason::MissingEntityEvidence
    );
    for surface in ["peace", "in the craziness of life", "moments of joy"] {
        let resolved = client.resolve(SPACE, surface, 0).await;
        assert!(
            resolved.candidate_ids.is_empty() && resolved.resolved_entity == [0; 16],
            "{surface}: {resolved:?}"
        );
    }
    server.stop().await;
}

const LEXICAL_CASES: &[(&str, &str, &str, FactType)] = &[
    ("F01", "Ran 5 km in 27 minutes this morning along the Charles River trail.", "Ran", FactType::Event),
    ("F02", "My order #A-7731 arrived yesterday but the blender lid was cracked.", "arrived", FactType::Event),
    ("F03", "The payments-api deploy at 02:10 UTC rolled out v4.2, and checkout error rates rose to 7% until Marco rolled it back about forty minutes later.", "rolled out", FactType::Event),
    ("F04", "Patient Jorge Ruiz reports chest tightness for the past two weeks, worse when climbing stairs; denies fever.", "denies", FactType::State),
    ("F05", "Rent for unit 4B goes up from $1,850 to $1,920 starting October 1st, and the parking spot is no longer included.", "goes up", FactType::Attribute),
    ("F06", "Either party may terminate this Agreement on 60 days' written notice, except that Supplier may not terminate during the first contract year.", "terminate", FactType::Rule),
    ("F07", "Ana turned down our offer last Friday — she's going with Stripe instead, but said she'd reconsider if we could match the remote policy.", "turned down", FactType::Event),
    ("F08", "Truck 12 left the Memphis depot at noon with 18 pallets; 3 of them were for Acme and will be dropped at their Dallas warehouse tomorrow.", "left", FactType::Event),
    ("F09", "My brother told me Dad didn't actually sell the cabin in Tahoe last spring like we thought — he only listed it, and pulled the listing after Mom's surgery in June.", "sell", FactType::Event),
    ("F10", "Batch 7 of the catalyst lost about 40% activity after two freeze–thaw cycles, unlike batch 5, which held steady; if this holds for batch 8 we'll switch storage to −80 °C next week.", "lost", FactType::State),
];

#[tokio::test]
async fn predicates_resolve_to_declared_vocabulary() {
    let script = Script::new().await;
    for &(_, text, surface, fact_type) in LEXICAL_CASES {
        script.set(text, &[], move |_| {
            let mut row = candidate(text, surface, fact_type);
            row["evidence"] = json!([citation(text, text)]);
            vec![row]
        });
    }
    const ALIASED: &str = "The rotor is a constituent of Pump 7.";
    script.set(
        ALIASED,
        &[("rotor", "item"), ("Pump 7", "item")],
        |prompt| {
            let alias = relationship(
                prompt,
                "assertions:part_of",
                "is a constituent of",
                &[("part", "rotor"), ("whole", "Pump 7")],
            );
            let mut conflicting = alias.clone();
            let declaration = prompt["predicates"]
                .as_array()
                .unwrap()
                .iter()
                .find(|row| row["key"] == "assertions:located_in")
                .unwrap();
            conflicting["predicate_id"] = declaration["id"].clone();
            vec![alias, conflicting]
        },
    );

    let dir = tempfile::tempdir().unwrap();
    let (server, mut client, mut events) = script.start(dir.path()).await;
    for &(id, text, surface, fact_type) in LEXICAL_CASES {
        let memory = encode(&mut client, text, None).await;
        let inspected = settled(&mut client, &mut events, memory).await;
        let [row] = assertions(&inspected).assertions() else {
            panic!("{id}: {inspected:?}")
        };
        let predicate = row.predicate.as_ref().unwrap();
        assert_eq!(predicate.resolution, PredicateResolution::Open, "{id}");
        assert_eq!(predicate.text.as_deref(), Some(surface), "{id}");
        assert_eq!(predicate.span, Some(quote(text, surface)), "{id}");
        assert_eq!(
            row.kind,
            if fact_type == FactType::Event {
                AssertionKind::Event
            } else {
                AssertionKind::State
            },
            "{id}"
        );
        if id == "F10" {
            assert!(
                inspected.artifact.keyword_fields.iter().any(|field| {
                    field.field == "memory_text" && field.terms.iter().any(|term| term == surface)
                }),
                "{id}: lexical evidence for {surface:?}"
            );
        }
        assert!(
            inspected
                .diagnostics
                .as_ref()
                .unwrap()
                .relationships
                .as_ref()
                .is_none_or(|section| section.rows.is_empty()),
            "{id}"
        );
    }

    let memory = encode(&mut client, ALIASED, None).await;
    let inspected = settled(&mut client, &mut events, memory).await;
    let view = assertions(&inspected);
    let [row] = view.assertions() else {
        panic!("{view:?}")
    };
    assert!(is_declared(row));
    let diagnostics = inspected.diagnostics.as_ref().unwrap();
    let docs = &diagnostics.relationships.as_ref().unwrap().rows;
    let [doc] = docs.as_slice() else {
        panic!("{docs:?}")
    };
    let rotor = client.extracted_entity(SPACE, "rotor").await.0;
    let pump = client.extracted_entity(SPACE, "Pump 7").await.0;
    assert_eq!((doc.subject_id, doc.object_id), (rotor, pump));
    let edges = relations_from(&mut client, rotor, "assertions:part_of").await;
    let [edge] = edges.as_slice() else {
        panic!("{edges:?}")
    };
    assert_eq!((edge.from_entity, edge.to_entity), (rotor, pump));
    assert_eq!(edge.relation_type, "assertions:part_of");
    let AdmitReceiptView::Completed { outcomes, .. } = &view.receipt.as_ref().unwrap().admit else {
        panic!("{view:?}")
    };
    assert_eq!(
        outcomes.rows()[1].disposition,
        AdmissionDisposition::Dropped(AdmissionReason::InvalidReference)
    );
    server.stop().await;
}

#[tokio::test]
async fn directional_predicates_keep_role_order() {
    let script = Script::new().await;
    script.set(D29, &d29_detections(), |prompt| {
        vec![
            relationship(
                prompt,
                "assertions:part_of",
                "beach in Tampa",
                &[("whole", "Tampa"), ("part", "beach")],
            ),
            relationship(
                prompt,
                "assertions:located_in",
                "beach in Tampa",
                &[("site", "beach"), ("enclosure", "Tampa")],
            ),
            ownership(prompt),
        ]
    });
    let dir = tempfile::tempdir().unwrap();
    let (server, mut client, mut events) = script.start(dir.path()).await;
    let memory = encode(&mut client, D29, Some(d29_source())).await;
    let inspected = settled(&mut client, &mut events, memory).await;
    let beach = client.extracted_entity(SPACE, "beach").await.0;
    let tampa = client.extracted_entity(SPACE, "Tampa").await.0;
    let nate = client.extracted_entity(SPACE, "Nate").await.0;
    let turtles = client.extracted_entity(SPACE, "turtles").await.0;
    let view = assertions(&inspected);
    let docs = &inspected
        .diagnostics
        .as_ref()
        .unwrap()
        .relationships
        .as_ref()
        .unwrap()
        .rows;
    assert_eq!(view.total_assertions(), 3);
    assert_eq!(docs.len(), 3);
    for (row, (key, expected_from, expected_to)) in view.assertions().iter().zip([
        ("assertions:part_of", beach, tampa),
        ("assertions:located_in", beach, tampa),
        ("assertions:owns", nate, turtles),
    ]) {
        let [from, to] = row.roles() else {
            panic!("{row:?}")
        };
        assert_eq!(
            (from.slot, to.slot),
            (StructuralSlot::Subject, StructuralSlot::Object)
        );
        let (
            AssertionValueView::Entity { id: from, .. },
            AssertionValueView::Entity { id: to, .. },
        ) = (&from.value, &to.value)
        else {
            panic!("{row:?}")
        };
        assert_eq!(
            (from.to_bytes(), to.to_bytes()),
            (expected_from, expected_to)
        );
        assert!(is_declared(row));
        let edges = relations_from(&mut client, expected_from, key).await;
        let [edge] = edges.as_slice() else {
            panic!("{key}: {edges:?}")
        };
        assert_eq!(
            (edge.from_entity, edge.to_entity),
            (expected_from, expected_to)
        );
        assert!(relations_from(&mut client, expected_to, key)
            .await
            .is_empty());
    }
    let mut document_endpoints: Vec<_> = docs
        .iter()
        .map(|doc| (doc.subject_id, doc.object_id))
        .collect();
    let mut expected_endpoints = [(beach, tampa), (beach, tampa), (nate, turtles)];
    document_endpoints.sort_unstable();
    expected_endpoints.sort_unstable();
    assert_eq!(document_endpoints, expected_endpoints);
    server.stop().await;
}

#[tokio::test]
async fn derivations_follow_assertion_lifecycle() {
    let script = Script::new().await;
    script.set(D29, &d29_detections(), |prompt| {
        vec![movement(prompt), ownership(prompt)]
    });
    let dir = tempfile::tempdir().unwrap();
    let (server, mut client, mut events) = script.start(dir.path()).await;
    let memory = encode(&mut client, D29, Some(d29_source())).await;
    let before = settled(&mut client, &mut events, memory).await;
    assert_eq!(assertions(&before).total_assertions(), 2);
    let tampa = client.extracted_entity(SPACE, "Tampa").await.0;
    assert_eq!(
        assertions(&before).assertions()[0]
            .assertion_id
            .generation()
            .get(),
        1
    );
    assert_eq!(
        before
            .diagnostics
            .as_ref()
            .unwrap()
            .relationships
            .as_ref()
            .unwrap()
            .rows
            .len(),
        1
    );
    server.stop().await;
    let (_, records) = support_derived::active_records(dir.path(), SPACE, None);
    let prior_records = dir.path().join("before-replace.redb");
    std::fs::copy(records, &prior_records).unwrap();

    let calls = script.calls();
    script.set(D29, &[], |_| vec![]);
    let (server, mut client) = script.boot(dir.path()).await;
    let recovered = inspect(&mut client, memory).await;
    assert_eq!(assertions(&recovered), assertions(&before));
    assert_eq!(client.extracted_entity(SPACE, "Tampa").await.0, tampa);
    assert_eq!(script.calls(), calls);

    server.stop().await;
    support_assertions::seed_retry(
        dir.path(),
        memory,
        before.artifact.record.as_ref().unwrap().ingested_at,
    );
    let (server, mut client) = script.boot(dir.path()).await;
    let Some(replaced) = wait_for_inspect(&mut client, memory, |value| {
        value
            .assertion_inspect
            .as_ref()
            .is_some_and(|view| view.total_assertions() == 0)
    })
    .await
    else {
        server.stop().await;
        support_assertions::check_stalled_retry(dir.path(), &prior_records, memory, D29);
        panic!("native inspection did not publish the replacement for {memory:?}");
    };

    assert_eq!(script.calls(), calls + 1);
    let before_receipt = assertions(&before).receipt.as_ref().unwrap();
    let replacement_receipt = assertions(&replaced).receipt.as_ref().unwrap();
    assert_ne!(replacement_receipt, before_receipt);
    let projection = replaced.diagnostics.as_ref().unwrap();
    assert!(projection
        .occurrences
        .as_ref()
        .is_none_or(|section| section.rows.is_empty()));
    assert!(projection
        .relationships
        .as_ref()
        .is_none_or(|section| section.rows.is_empty()));
    server.stop().await;

    let (server, mut client) = script.boot(dir.path()).await;
    assert_eq!(
        assertions(&inspect(&mut client, memory).await),
        assertions(&replaced)
    );
    assert_eq!(script.calls(), calls + 1);
    script.set(D29, &d29_detections(), |prompt| {
        vec![movement(prompt), ownership(prompt)]
    });
    let mut events = support_derived::Subscription::open(&server, SPACE).await;
    let populated = encode(&mut client, D29, Some(d29_source())).await;
    let populated_inspection = settled(&mut client, &mut events, populated).await;
    assert_eq!(assertions(&populated_inspection).total_assertions(), 2);
    for id in [memory, populated] {
        client.forget(SPACE, "test-reader", id.raw()).await;
        assert_hidden(&mut client, SPACE, id).await;
        support_assertions::forget_hard(&mut client, id).await;
    }
    server.stop().await;
    support_assertions::replay_replacement(dir.path(), &prior_records, memory, populated, D29);

    let (server, mut client) = script.boot(dir.path()).await;
    assert_hidden(&mut client, SPACE, memory).await;
    assert_hidden(&mut client, SPACE, populated).await;
    assert_eq!(script.calls(), calls + 2);
    server.stop().await;
}

#[tokio::test]
async fn memory_fields_not_in_text() {
    let script = Script::new().await;
    script.set(D29, &[], |_| vec![]);
    let dir = tempfile::tempdir().unwrap();
    let (server, mut client, mut events) = script.start(dir.path()).await;
    client.create_space(SIBLING, "test-reader").await;
    let context = d29_source();
    let memory = encode(&mut client, D29, Some(context.clone())).await;
    let inspected = settled(&mut client, &mut events, memory).await;
    assert_eq!(inspected.text, D29);
    assert_eq!(inspected.source_context.as_ref(), Some(&(&context).into()));
    let record = inspected.artifact.record.as_ref().unwrap();
    assert_eq!(record.text_len as usize, D29.len());
    assert_eq!(record.created_at, context.created_at().map(Into::into));
    let memory_terms = &inspected
        .artifact
        .keyword_fields
        .iter()
        .find(|field| field.field == "memory_text")
        .unwrap()
        .terms;
    assert!(
        memory_terms.iter().any(|term| term == "beach"),
        "{memory_terms:?}"
    );
    assert_hidden(&mut client, SIBLING, memory).await;

    let control = encode(&mut client, D29, None).await;
    let control = settled(&mut client, &mut events, control).await;
    assert_eq!(control.text, D29);
    assert_eq!(control.source_context, None);
    assert_eq!(
        inspected.artifact.keyword_fields,
        control.artifact.keyword_fields
    );
    assert_eq!(inspected.artifact.vector, control.artifact.vector);
    assert_eq!(script.embedding_inputs(), [D29, D29]);
    server.stop().await;
}

fn is_declared(row: &AssertionInspectRow) -> bool {
    row.predicate
        .as_ref()
        .is_some_and(|predicate| matches!(predicate.resolution, PredicateResolution::Declared(_)))
}

fn assert_entity(filler: &AssertionFillerView, id: [u8; 16], citation: Citation) {
    assert!(
        matches!(filler.value, AssertionValueView::Entity { id: actual, .. } if actual.to_bytes() == id)
    );
    assert_eq!(filler.citation, citation);
}

fn assert_unresolved_time(row: &AssertionInspectRow) {
    let time = row.time().unwrap().validate().unwrap();
    assert_eq!(
        time.resolve(|_| None).start(),
        AssertionTimeBound::Unresolved
    );
}
