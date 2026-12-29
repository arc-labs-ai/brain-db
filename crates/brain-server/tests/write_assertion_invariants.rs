#![cfg(target_os = "linux")]

use std::time::Duration;

use brain_core::nodes::assertion_derivation::{
    AdmissionDiagnosticKind, AdmissionDisposition, AdmissionReason, ComposeDisposition,
    ComposeReason,
};
use brain_core::nodes::relation::GenericRelationSlot;
use brain_core::nodes::source_context::SourceIdentity;
use brain_core::nodes::{
    AssertionKind, AssertionTimeBound, AssertionTimeBounds, Attachment, AudienceMember, Citation,
    CreatedAt, Modality, PredicateResolution, Recurrence, Source, SourceContext,
    SourceContextParts, StructuralSlot, Zone,
};
use brain_core::time::{CivilDateTime, TimePoint, TimePrecision};
use brain_core::MemoryId;
use brain_protocol::ops::assertion_read::{
    AdmitReceiptView, AssertionFallbackView, AssertionFillerView, AssertionInspectRow,
    AssertionValueView, ComposeReceiptView, DetectReceiptView,
};
use serde_json::{json, Value};

use brain_server::config;
mod support_assertions;
mod support_derived;
#[allow(dead_code, unused_imports)]
mod support_extraction_provider;
mod support_harness;

use support_assertions::{
    assert_hidden, assertions, candidate, cited_candidate, declared_candidate, encode, encode_ack,
    entity_finding, finding, inspect, literal, quote, relations_from, settled, source_person,
    wait_for_inspect, Script, SPACE,
};
use support_derived::Space;

const AVIARY_TRANSFER: &str = "Avelrix, a spare rotor is on the desk. Just yesterday I took my kestrels to the aviary in Veldrix. During instrument checks they always bring me quiet focus.";
const SIBLING: Space = Space::new(SPACE.namespace, "sibling");

fn date(year: i32, month: u8, day: u8, hour: u8, minute: u8) -> CivilDateTime {
    CivilDateTime::new(year, month, day, hour, minute, 0, 0).unwrap()
}

fn source(
    text: &str,
    created_at: Option<CreatedAt>,
    creator: Option<&str>,
    primary_audience: Option<&str>,
) -> SourceContext {
    let identity = |name: &str| SourceIdentity::new(name.into()).unwrap();
    SourceContext::new(
        SourceContextParts {
            created_at,
            creator: creator.map(identity),
            submitter: None,
            audience: primary_audience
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
        text,
    )
    .unwrap()
}

fn aviary_transfer_source() -> SourceContext {
    source(
        AVIARY_TRANSFER,
        Some(floating_created_at(date(2024, 2, 15, 0, 6))),
        Some("Neralvo"),
        Some("Avelrix"),
    )
}

fn floating_created_at(dt: CivilDateTime) -> CreatedAt {
    CreatedAt::new(
        TimePoint::Civil(dt),
        TimePrecision::Minute,
        Some(Zone::Floating),
    )
    .unwrap()
}

fn time_slot(
    surface: &str,
    quote: Value,
    value: Option<&str>,
    precision: &str,
    anchor: Value,
) -> Value {
    json!({"slot": "time", "value": {"time": {
        "text": surface, "span": quote, "value": value, "precision": precision,
        "zone": "floating", "approximate": false, "anchor": anchor
    }}})
}

fn movement(prompt: &Value) -> Value {
    let mut row = declared_candidate(
        prompt,
        "assertions:move",
        "took",
        AssertionKind::Event,
        &[
            ("mover", source_person("creator")),
            ("movement", literal(AVIARY_TRANSFER, "took")),
            ("patient", entity_finding(prompt, "kestrels")),
            ("destination", entity_finding(prompt, "aviary")),
        ],
    );
    row["text"] = json!("Just yesterday I took my kestrels to the aviary in Veldrix");
    row["circumstances"] = json!([time_slot(
        "yesterday",
        finding(prompt, "yesterday"),
        Some("2024-02-14"),
        "day",
        json!("one day before source creation"),
    )]);
    row
}

fn relationship(
    prompt: &Value,
    predicate: &str,
    surface: &str,
    endpoints: &[(&str, &str); 2],
) -> Value {
    let bindings = endpoints.map(|(role, surface)| (role, entity_finding(prompt, surface)));
    let mut row = declared_candidate(prompt, predicate, surface, AssertionKind::State, &bindings);
    row["text"] = json!(surface);
    row
}

fn ownership(prompt: &Value) -> Value {
    let mut row = declared_candidate(
        prompt,
        "assertions:owns",
        "my",
        AssertionKind::State,
        &[
            ("holding", entity_finding(prompt, "kestrels")),
            ("owner", source_person("creator")),
        ],
    );
    row["text"] = json!("my kestrels");
    row
}

fn aviary_transfer_detections() -> [(&'static str, &'static str); 4] {
    [
        ("kestrels", "animal"),
        ("aviary", "place"),
        ("Veldrix", "place"),
        ("yesterday", "time_expression"),
    ]
}

#[tokio::test]
async fn turn_angles_bind_to_declared_and_source_roles() {
    const ADDRESSED: &str = "You moved the crate.";
    let script = Script::new().await;
    let detections = [
        ("Avelrix", "person"),
        ("quiet focus", "state"),
        ("During instrument checks", "condition"),
    ];
    let detections: Vec<_> = aviary_transfer_detections()
        .into_iter()
        .chain(detections)
        .collect();
    script.set(AVIARY_TRANSFER, &detections, |prompt| {
        let event = movement(prompt);
        let mut state = declared_candidate(
            prompt,
            "assertions:affect",
            "bring",
            AssertionKind::State,
            &[
                ("cause", entity_finding(prompt, "kestrels")),
                ("effect", literal(AVIARY_TRANSFER, "quiet focus")),
                ("experiencer", source_person("creator")),
                (
                    "condition",
                    literal(AVIARY_TRANSFER, "During instrument checks"),
                ),
            ],
        );
        state["text"] = json!("During instrument checks they always bring me quiet focus");
        state["recurrence"] = json!("recurring");
        let possession = ownership(prompt);
        vec![
            event,
            state,
            possession,
            relationship(
                prompt,
                "assertions:located_in",
                "aviary in Veldrix",
                &[("site", "aviary"), ("enclosure", "Veldrix")],
            ),
        ]
    });
    script.set(ADDRESSED, &[("crate", "item")], |prompt| {
        vec![declared_candidate(
            prompt,
            "assertions:move",
            "moved",
            AssertionKind::Event,
            &[
                ("mover", source_person("audience")),
                ("movement", literal(ADDRESSED, "moved")),
                ("patient", entity_finding(prompt, "crate")),
            ],
        )]
    });

    let dir = tempfile::tempdir().unwrap();
    let (server, mut client, mut events) = script.start(dir.path()).await;
    let memory = encode(&mut client, AVIARY_TRANSFER, Some(aviary_transfer_source())).await;
    let inspected = settled(&mut client, &mut events, memory).await;
    let view = assertions(&inspected);
    let [event, state, possession, containment] = view.assertions() else {
        panic!("{view:?}");
    };
    let neralvo = client.extracted_entity(SPACE, "Neralvo").await.0;
    let kestrels = client.extracted_entity(SPACE, "kestrels").await.0;
    let aviary = client.extracted_entity(SPACE, "aviary").await.0;
    let veldrix = client.extracted_entity(SPACE, "Veldrix").await.0;
    for row in [event, state, possession, containment] {
        assert!(is_declared(row));
    }
    assert_entity(&event.roles()[0], neralvo, Citation::Creator);
    assert!(event.roles().iter().any(|role| role.value
        == AssertionValueView::Literal("took".into())
        && role.citation == Citation::Span(quote(AVIARY_TRANSFER, "took"))));
    for (id, text) in [(kestrels, "kestrels"), (aviary, "aviary")] {
        let field = event
            .roles()
            .iter()
            .chain(event.circumstances())
            .find(|role| role.citation == Citation::Span(quote(AVIARY_TRANSFER, text)))
            .unwrap();
        assert_entity(field, id, Citation::Span(quote(AVIARY_TRANSFER, text)));
    }
    let time = event.time().expect("cited event time");
    assert_eq!(time.precision, TimePrecision::Day);
    assert_eq!(time.span, Some(quote(AVIARY_TRANSFER, "yesterday")));
    assert_eq!(
        time.validate().unwrap().resolve(|_| None).start(),
        AssertionTimeBound::Known(TimePoint::Civil(date(2024, 2, 14, 0, 0)))
    );
    assert_eq!(state.recurrence, Recurrence::Recurring);
    assert!(state.roles().iter().any(|role| role.citation == Citation::Creator
        && matches!(role.value, AssertionValueView::Entity { id, .. } if id.to_bytes() == neralvo)));
    for (from, key, to) in [
        (neralvo, "assertions:owns", kestrels),
        (aviary, "assertions:located_in", veldrix),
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
        .find(|row| row.span == quote(AVIARY_TRANSFER, "Avelrix"))
        .unwrap();
    assert!(unused.rows().contains(&uncited.id));
    // The uncited vocative cites nothing; Avelrix is known as the declared addressee.
    let avelrix = client.resolve(SPACE, "Avelrix", 0).await;
    assert_eq!(
        avelrix.outcome,
        brain_protocol::ResolutionOutcomeWire::Resolved
    );
    assert!(![neralvo, kestrels, aviary, veldrix].contains(&avelrix.resolved_entity));

    let addressed_source = source(ADDRESSED, None, Some("Neralvo"), Some("Jorvexa"));
    let memory = encode(&mut client, ADDRESSED, Some(addressed_source)).await;
    let inspected = settled(&mut client, &mut events, memory).await;
    let [addressed] = assertions(&inspected).assertions() else {
        panic!("{inspected:?}");
    };
    let jorvexa = client.extracted_entity(SPACE, "Jorvexa").await.0;
    assert_ne!(jorvexa, neralvo);
    assert_entity(&addressed.roles()[0], jorvexa, Citation::PrimaryAudience);
    assert_eq!(script.calls(), 3);
    server.stop().await;
}

#[tokio::test]
async fn fresh_space_encode_settles_when_composition_outlasts_the_cycle() {
    let script = Script::with_compose_delay(Duration::from_secs(6)).await;
    script.set(AVIARY_TRANSFER, &aviary_transfer_detections(), |prompt| {
        vec![movement(prompt)]
    });
    let dir = tempfile::tempdir().unwrap();
    let (server, mut client, mut events) = script.start(dir.path()).await;

    let ack = encode_ack(&mut client, AVIARY_TRANSFER, Some(aviary_transfer_source())).await;
    events.wait_for_settlement(ack.lsn).await;
    let inspected = inspect(&mut client, MemoryId::from_raw(ack.memory_id)).await;

    assert_eq!(assertions(&inspected).assertions().len(), 1);
    assert!(assertions(&inspected).receipt.is_some());
    assert_eq!(script.calls(), 1);
    server.stop().await;
}

#[tokio::test]
async fn assertion_times_anchor_on_source_creation() {
    let script = Script::new().await;
    script.set(AVIARY_TRANSFER, &aviary_transfer_detections(), |prompt| {
        vec![movement(prompt)]
    });
    let dir = tempfile::tempdir().unwrap();
    let (server, mut client, mut events) = script.start(dir.path()).await;
    let context = aviary_transfer_source();
    let memory = encode(&mut client, AVIARY_TRANSFER, Some(context.clone())).await;
    let inspected = settled(&mut client, &mut events, memory).await;
    let record = inspected.artifact.record.as_ref().unwrap();
    assert_eq!(record.created_at, context.created_at().map(Into::into));
    assert!(record.ingested_at > 0);
    let [row] = assertions(&inspected).assertions() else {
        panic!("{inspected:?}")
    };
    let interval = AssertionTimeBounds::new(
        AssertionTimeBound::Known(TimePoint::Civil(date(2024, 2, 14, 0, 0))),
        AssertionTimeBound::Known(TimePoint::Civil(date(2024, 2, 15, 0, 0))),
    )
    .unwrap();
    let time = row.time().expect("cited event time");
    assert_eq!(time.validate().unwrap().resolve(|_| None), interval);
    assert_eq!(time.span, Some(quote(AVIARY_TRANSFER, "yesterday")));
    assert_eq!(time.text.as_deref(), Some("yesterday"));
    assert_eq!(time.precision, TimePrecision::Day);
    assert!(!time.approximate);
    let receipt = assertions(&inspected).receipt.as_ref().unwrap();
    let DetectReceiptView::Completed { findings } = &receipt.detect else {
        panic!("expected completed detection");
    };
    let time_finding = findings
        .rows()
        .iter()
        .find(|finding| finding.span == quote(AVIARY_TRANSFER, "yesterday"))
        .unwrap();
    // No role cites the detected "Veldrix": it is kept as a mention of its
    // quoted words, so its finding is unused like the time's.
    let mention = findings
        .rows()
        .iter()
        .find(|finding| finding.span == quote(AVIARY_TRANSFER, "Veldrix"))
        .unwrap();
    let ComposeReceiptView::Completed {
        used,
        unused,
        outcomes,
        ..
    } = &receipt.compose
    else {
        panic!("expected completed composition");
    };
    assert_eq!(used.rows().len(), 2);
    let mut expected_unused = [mention.id, time_finding.id];
    expected_unused.sort_unstable();
    assert_eq!(unused.rows(), &expected_unused);
    assert_eq!(
        time.explanation.as_ref().unwrap().anchor.as_deref(),
        Some("one day before source creation")
    );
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
    script.set(UNKNOWN, &[], |prompt| {
        let mut plain = candidate(UNKNOWN, "moved", AssertionKind::Event);
        plain["text"] = json!("Élan moved");
        let mut anchored = candidate(UNKNOWN, "moved", AssertionKind::Event);
        anchored["text"] = json!("moved last spring");
        anchored["circumstances"] = json!([time_slot(
            "last spring",
            Value::Null,
            prompt["source"]["created_at"].as_str().map(|_| "2024-21"),
            "season",
            json!("the preceding spring relative to source creation"),
        )]);
        let mut unsupported = candidate(UNKNOWN, "timestamp", AssertionKind::Event);
        unsupported["text"] = json!("without a timestamp");
        unsupported["circumstances"] = json!([time_slot(
            "without a timestamp",
            Value::Null,
            None,
            "unknown",
            json!("no dated anchor in the text"),
        )]);
        let mut bad_quote = plain.clone();
        bad_quote["text"] = json!("Élan moved yesterday");
        vec![plain, anchored, bad_quote, unsupported]
    });
    let memory = encode(&mut client, UNKNOWN, None).await;
    let inspected = settled(&mut client, &mut events, memory).await;
    let rows = assertions(&inspected);
    assert!(inspected.artifact.record.as_ref().unwrap().ingested_at > 0);
    assert_eq!(inspected.artifact.record.as_ref().unwrap().created_at, None);
    let [plain, anchored, unsupported] = rows.assertions() else {
        panic!("{rows:?}");
    };
    assert_unresolved_time(plain);
    assert!(plain.time().unwrap().span.is_none());
    assert_unresolved_time(anchored);
    assert_unresolved_time(unsupported);
    assert_eq!(
        anchored
            .time()
            .unwrap()
            .explanation
            .as_ref()
            .unwrap()
            .anchor
            .as_deref(),
        Some("the preceding spring relative to source creation")
    );
    let AdmitReceiptView::Completed { outcomes, .. } = &rows.receipt.as_ref().unwrap().admit else {
        panic!("admission receipt missing");
    };
    assert_eq!(outcomes.rows().len(), 4);
    assert_eq!(
        outcomes.rows()[2].disposition,
        AdmissionDisposition::Dropped(AdmissionReason::ComposeRejected(
            ComposeReason::QuoteNotFound
        ),)
    );

    let anchor = source(
        UNKNOWN,
        Some(floating_created_at(date(2025, 6, 1, 12, 0))),
        None,
        None,
    );
    let memory = encode(&mut client, UNKNOWN, Some(anchor)).await;
    let inspected = settled(&mut client, &mut events, memory).await;
    let [plain, anchored, unsupported] = assertions(&inspected).assertions() else {
        panic!("{inspected:?}");
    };
    assert_unresolved_time(plain);
    let season = anchored.time().unwrap();
    assert_eq!(season.value.as_deref(), Some("2024-21"));
    assert_eq!(season.precision, TimePrecision::Season);
    assert_eq!(season.span, Some(quote(UNKNOWN, "last spring")));
    assert_unresolved_time(unsupported);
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
    // A source time written without an offset reads as UTC, the memory's
    // said-at, and the event posting carries that instant.
    let said_at = brain_metadata::tables::memory::said_at_instant(&context).unwrap();
    assert_eq!(
        i128::from(said_at),
        date(2024, 2, 15, 0, 6).utc_nanos(),
        "said-at of a floating source time"
    );
    assert_eq!(
        posting.created_at_unix_nanos(),
        Some(u64::try_from(said_at).unwrap())
    );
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
            let mut good = candidate(TEXT, "moved", AssertionKind::Event);
            good["circumstances"] = json!([time_slot(
                "yesterday",
                finding(prompt, "yesterday"),
                None,
                "day",
                Value::Null
            )]);
            let mut malformed = good.clone();
            malformed["circumstances"][0]["value"]["time"]["value"] = json!("2026-02-30");
            let mut bad_quote = good.clone();
            bad_quote["text"] = json!("Élan moved yesterday underneath the awning.");
            let mut bad_role = good.clone();
            bad_role["roles"] = json!([{
                "slot": "origin",
                "value": {"literal": {"text": "threshold", "citation": {"quote": "threshold"}}}
            }]);
            vec![good, malformed, bad_quote, bad_role, json!(false)]
        },
    );
    let dir = tempfile::tempdir().unwrap();
    let (server, mut client, mut events) = script.start(dir.path()).await;
    let memory = encode(&mut client, TEXT, None).await;
    let inspected = settled(&mut client, &mut events, memory).await;
    let view = assertions(&inspected);
    assert_eq!(view.assertions.total(), 2);
    let receipt = view.receipt.as_ref().unwrap();
    let DetectReceiptView::Completed { findings } = &receipt.detect else {
        panic!("{receipt:?}")
    };
    let ComposeReceiptView::Completed {
        used,
        unused,
        outcomes,
        ..
    } = &receipt.compose
    else {
        panic!("{receipt:?}")
    };
    let finding = |surface| {
        findings
            .rows()
            .iter()
            .find(|row| row.span.slice(TEXT).unwrap() == surface)
            .unwrap()
            .id
    };
    // No role cites the detected "awning": it is kept as a mention of its
    // quoted words, so its finding is unused like the time's.
    assert!(used.rows().is_empty(), "{used:?}");
    let mut expected_unused = [finding("yesterday"), finding("awning")];
    expected_unused.sort_unstable();
    assert_eq!(unused.rows(), &expected_unused);
    let actual = outcomes.rows();
    assert_eq!(actual.len(), 4);
    assert_eq!(actual[0].outcome, ComposeDisposition::Decoded);
    assert_eq!(actual[1].outcome, ComposeDisposition::Decoded);
    let refused = [
        (ComposeReason::QuoteNotFound, "facts[2].quote"),
        (ComposeReason::InvalidSchema, "facts[4]"),
    ];
    for (row, (reason, path)) in actual[2..].iter().zip(refused) {
        let refusal = row.outcome.refusal().unwrap();
        assert_eq!(refusal.reason(), reason);
        assert_eq!(refusal.path().to_string(), path);
    }
    let AdmitReceiptView::Completed {
        outcomes,
        downgrades,
        diagnostics,
    } = &receipt.admit
    else {
        panic!("{receipt:?}");
    };
    assert_eq!(outcomes.rows().len(), actual.len());
    for (index, admitted) in view.assertions().iter().enumerate() {
        assert_eq!(outcomes.rows()[index].ordinal, actual[index].ordinal);
        assert_eq!(
            outcomes.rows()[index].disposition,
            AdmissionDisposition::Admitted(admitted.assertion_id)
        );
    }
    for (compose, admit) in actual[2..].iter().zip(&outcomes.rows()[2..]) {
        let Some(refusal) = compose.outcome.refusal() else {
            panic!("{compose:?}")
        };
        assert_eq!(admit.ordinal, compose.ordinal);
        assert_eq!(
            admit.disposition,
            AdmissionDisposition::Dropped(AdmissionReason::ComposeRejected(refusal.reason()))
        );
    }
    assert!(downgrades.rows().is_empty());
    assert!(diagnostics.rows().iter().any(|row| {
        row.0.ordinal == actual[0].ordinal
            && row.0.kind == AdmissionDiagnosticKind::SlotQuoteNotFound
            && row.0.path == Some("facts[3].roles[0].quote".parse().unwrap())
    }));
    assert!(diagnostics.rows().iter().any(|row| {
        row.0.ordinal == actual[1].ordinal
            && row.0.kind == AdmissionDiagnosticKind::TimeInvalidEdtf
            && row.0.path == Some("facts[1].time.value".parse().unwrap())
    }));
    let degraded = view.assertions()[1].time().unwrap();
    assert_eq!(degraded.value, None);
    assert_eq!(degraded.precision, TimePrecision::Unknown);
    assert_eq!(degraded.span, Some(quote(TEXT, "yesterday")));
    server.stop().await;
}

#[tokio::test]
async fn literals_never_become_entities() {
    let script = Script::new().await;
    script.set(
        AVIARY_TRANSFER,
        &[
            ("kestrels", "animal"),
            ("quiet focus", "state"),
            ("During instrument checks", "condition"),
        ],
        |prompt| {
            let declared = declared_candidate(
                prompt,
                "assertions:affect",
                "bring",
                AssertionKind::State,
                &[
                    ("cause", entity_finding(prompt, "kestrels")),
                    ("effect", literal(AVIARY_TRANSFER, "quiet focus")),
                    ("experiencer", source_person("creator")),
                    (
                        "condition",
                        literal(AVIARY_TRANSFER, "During instrument checks"),
                    ),
                ],
            );
            let mut unsupported = candidate(AVIARY_TRANSFER, "bring", AssertionKind::State);
            unsupported["text"] = json!("bring me quiet focus");
            unsupported["roles"] = json!([
                {"slot": "object", "value": literal(AVIARY_TRANSFER, "quiet focus")}
            ]);
            vec![declared, unsupported]
        },
    );
    let dir = tempfile::tempdir().unwrap();
    let (server, mut client, mut events) = script.start(dir.path()).await;
    let memory = encode(&mut client, AVIARY_TRANSFER, Some(aviary_transfer_source())).await;
    let inspected = settled(&mut client, &mut events, memory).await;
    let view = assertions(&inspected);
    let [row, without_referent] = view.assertions() else {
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
                Some(span.slice(AVIARY_TRANSFER).unwrap())
            }
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(literal_slots, ["quiet focus", "During instrument checks"]);
    let AdmitReceiptView::Completed {
        outcomes,
        downgrades,
        ..
    } = &view.receipt.as_ref().unwrap().admit
    else {
        panic!("admission receipt missing");
    };
    let [accepted, literal_only] = outcomes.rows() else {
        panic!("{outcomes:?}");
    };
    assert_eq!(
        accepted.disposition,
        AdmissionDisposition::Admitted(row.assertion_id)
    );
    assert_eq!(
        literal_only.disposition,
        AdmissionDisposition::Admitted(without_referent.assertion_id)
    );
    let [object] = without_referent.roles() else {
        panic!("{without_referent:?}");
    };
    assert_eq!(
        object.value,
        AssertionValueView::Literal("quiet focus".into())
    );
    assert_eq!(
        object.citation,
        Citation::Span(quote(AVIARY_TRANSFER, "quiet focus"))
    );
    assert!(downgrades.rows().is_empty());
    for surface in ["quiet focus", "During instrument checks", "spare rotor"] {
        let resolved = client.resolve(SPACE, surface, 0).await;
        assert!(
            resolved.candidate_ids.is_empty() && resolved.resolved_entity == [0; 16],
            "{surface}: {resolved:?}"
        );
    }
    server.stop().await;
}

const LEXICAL_CASES: &[(&str, &str, &str, AssertionKind)] = &[
    ("F01", "Ran 5 km in 27 minutes this morning along the Charles River trail.", "Ran", AssertionKind::Event),
    ("F02", "My order #A-7731 arrived yesterday but the blender lid was cracked.", "arrived", AssertionKind::Event),
    ("F03", "The payments-api deploy at 02:10 UTC rolled out v4.2, and checkout error rates rose to 7% until Marco rolled it back about forty minutes later.", "rolled out", AssertionKind::Event),
    ("F04", "Patient Jorge Ruiz reports chest tightness for the past two weeks, worse when climbing stairs; denies fever.", "denies", AssertionKind::State),
    ("F05", "Rent for unit 4B goes up from $1,850 to $1,920 starting October 1st, and the parking spot is no longer included.", "goes up", AssertionKind::State),
    ("F06", "Either party may terminate this Agreement on 60 days' written notice, except that Supplier may not terminate during the first contract year.", "terminate", AssertionKind::State),
    ("F07", "Ana turned down our offer last Friday — she's going with Stripe instead, but said she'd reconsider if we could match the remote policy.", "turned down", AssertionKind::Event),
    ("F08", "Truck 12 left the Memphis depot at noon with 18 pallets; 3 of them were for Acme and will be dropped at their Dallas warehouse tomorrow.", "left", AssertionKind::Event),
    ("F09", "My brother told me Dad didn't actually sell the cabin in Tahoe last spring like we thought — he only listed it, and pulled the listing after Mom's surgery in June.", "sell", AssertionKind::Event),
    ("F10", "Batch 7 of the catalyst lost about 40% activity after two freeze–thaw cycles, unlike batch 5, which held steady; if this holds for batch 8 we'll switch storage to −80 °C next week.", "lost", AssertionKind::State),
];

#[tokio::test]
async fn predicates_resolve_to_declared_vocabulary() {
    use brain_metadata::relation::ops::{relation_list_from, RelationListFilter};
    use brain_metadata::relation::types::relation_type_lookup_by_qname;
    use brain_metadata::{AssertionProjection, DeclScope, MetadataDb, RowScope};

    const OPEN_SOURCE: &str = "Pump P7 backs up Pump P8; shift notes pending.";
    const OPEN_EVIDENCE: &str = "Pump P7 backs up Pump P8";
    const FRAGMENT: &str = "shift notes pending.";
    const OPEN_BASE_FORM: &str = "back_up";
    const OPEN_DEFINITION: &str = "Provide standby capacity for another unit.";
    let script = Script::new().await;
    for &(_, text, surface, kind) in LEXICAL_CASES {
        script.set(text, &[], move |_| {
            let mut row = candidate(text, surface, kind);
            if kind == AssertionKind::State {
                row["circumstances"] = json!([time_slot(
                    "",
                    Value::Null,
                    Some("2026-12-15"),
                    "day",
                    json!("as of source creation"),
                )]);
                row["circumstances"][0]["value"]["time"]["text"] = Value::Null;
            }
            vec![row]
        });
    }
    script.set(
        OPEN_SOURCE,
        &[("Pump P7", "item"), ("Pump P8", "item")],
        |prompt| {
            let mut open = candidate(OPEN_SOURCE, "backs up", AssertionKind::State);
            open["text"] = json!(OPEN_EVIDENCE);
            open["span"] = json!(quote(OPEN_SOURCE, OPEN_EVIDENCE));
            open["predicate"]["base_form"] = json!(OPEN_BASE_FORM);
            open["predicate"]["definition"] = json!(OPEN_DEFINITION);
            open["roles"] = json!([
                {"slot": "subject", "value": entity_finding(prompt, "Pump P7")},
                {"slot": "object", "value": entity_finding(prompt, "Pump P8")}
            ]);
            vec![
                open,
                cited_candidate(OPEN_SOURCE, FRAGMENT, AssertionKind::State),
            ]
        },
    );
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
            conflicting["links"] = json!([{"kind": "supports", "target": 999}]);
            vec![alias, conflicting]
        },
    );

    let dir = tempfile::tempdir().unwrap();
    let (server, mut client, mut events) = script.start(dir.path()).await;
    for &(id, text, surface, kind) in LEXICAL_CASES {
        let context = (kind == AssertionKind::State).then(|| {
            source(
                text,
                Some(floating_created_at(date(2026, 12, 15, 8, 0))),
                None,
                None,
            )
        });
        let memory = encode(&mut client, text, context).await;
        let inspected = settled(&mut client, &mut events, memory).await;
        let [row] = assertions(&inspected).assertions() else {
            panic!("{id}: {inspected:?}")
        };
        let predicate = row.predicate.as_ref().unwrap();
        assert_eq!(row.fallback, AssertionFallbackView::Open, "{id}");
        assert_eq!(predicate.resolution, PredicateResolution::Open, "{id}");
        assert_eq!(predicate.base_form.as_ref(), surface, "{id}");
        let unique = text.match_indices(surface).count() == 1;
        assert_eq!(predicate.text.as_deref(), unique.then_some(surface), "{id}");
        assert_eq!(predicate.span, unique.then(|| quote(text, surface)), "{id}");
        assert_eq!(row.kind, kind, "{id}");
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

    let open_memory = encode(&mut client, OPEN_SOURCE, None).await;
    let inspected = settled(&mut client, &mut events, open_memory).await;
    let [open, unstructured] = assertions(&inspected).assertions() else {
        panic!("{inspected:?}");
    };
    assert_eq!(open.fallback, AssertionFallbackView::Open);
    let predicate = open.predicate.as_ref().unwrap();
    assert_eq!(predicate.resolution, PredicateResolution::Open);
    assert_eq!(predicate.base_form.as_ref(), OPEN_BASE_FORM);
    assert_eq!(predicate.definition.as_ref(), OPEN_DEFINITION);
    assert_eq!(open.span.slice(OPEN_SOURCE).unwrap(), OPEN_EVIDENCE);
    assert_eq!(predicate.span, None);
    assert_eq!(
        unstructured.fallback,
        AssertionFallbackView::Unstructured { created_at: None }
    );
    assert!(unstructured.predicate.is_none());
    assert_eq!(unstructured.text.as_ref(), FRAGMENT);
    assert_eq!(unstructured.span.slice(OPEN_SOURCE).unwrap(), FRAGMENT);
    let from = client.extracted_entity(SPACE, "Pump P7").await.0.into();
    let to = client.extracted_entity(SPACE, "Pump P8").await.0.into();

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
    assert_eq!(edge.identity.relation_type, "assertions:part_of");
    let AdmitReceiptView::Completed { diagnostics, .. } = &view.receipt.as_ref().unwrap().admit
    else {
        panic!("{view:?}")
    };
    assert!(row.links().is_empty());
    assert!(diagnostics
        .rows()
        .iter()
        .any(|row| row.0.kind == AdmissionDiagnosticKind::InvalidFactLink));
    server.stop().await;

    let (identity, records) = support_derived::active_records(dir.path(), SPACE, None);
    let db = MetadataDb::open(records).unwrap();
    let txn = db.read_txn().unwrap();
    let scope = RowScope::new(open_memory.namespace(), identity.space());
    let filter = RelationListFilter {
        relation_type: None,
        current_only: true,
        limit: 0,
    };
    let projected = relation_list_from(&txn, scope, from, &filter).unwrap();
    let [edge] = projected.as_slice() else {
        panic!("{projected:?}");
    };
    assert_eq!((edge.from_entity, edge.to_entity), (from, to));
    let label = edge
        .open_label
        .as_ref()
        .expect("an open predicate labels its edge");
    assert_eq!(
        label.role.as_ref().map(|role| role.slot()),
        Some(GenericRelationSlot::Object)
    );
    assert!(
        label.predicate.is_some(),
        "the edge names its canonical predicate"
    );
    assert_eq!(
        AssertionProjection::Relation(edge.id)
            .sources(&txn, &edge.evidence, 8)
            .unwrap(),
        vec![(open_memory, open.assertion_id)],
        "the assertion that projected the edge"
    );
    let declarations = DeclScope::space(SPACE.namespace, SPACE.id());
    assert!(
        relation_type_lookup_by_qname(&txn, declarations, OPEN_BASE_FORM)
            .unwrap()
            .is_none()
    );
}

#[tokio::test]
async fn directional_predicates_keep_role_order() {
    let script = Script::new().await;
    script.set(AVIARY_TRANSFER, &aviary_transfer_detections(), |prompt| {
        let mut part = relationship(
            prompt,
            "assertions:part_of",
            "aviary in Veldrix",
            &[("part", "aviary"), ("whole", "Veldrix")],
        );
        part["roles"].as_array_mut().unwrap().swap(0, 1);
        vec![
            part,
            relationship(
                prompt,
                "assertions:located_in",
                "aviary in Veldrix",
                &[("site", "aviary"), ("enclosure", "Veldrix")],
            ),
            ownership(prompt),
        ]
    });
    let dir = tempfile::tempdir().unwrap();
    let (server, mut client, mut events) = script.start(dir.path()).await;
    let memory = encode(&mut client, AVIARY_TRANSFER, Some(aviary_transfer_source())).await;
    let inspected = settled(&mut client, &mut events, memory).await;
    let aviary = client.extracted_entity(SPACE, "aviary").await.0;
    let veldrix = client.extracted_entity(SPACE, "Veldrix").await.0;
    let neralvo = client.extracted_entity(SPACE, "Neralvo").await.0;
    let kestrels = client.extracted_entity(SPACE, "kestrels").await.0;
    let view = assertions(&inspected);
    let docs = &inspected
        .diagnostics
        .as_ref()
        .unwrap()
        .relationships
        .as_ref()
        .unwrap()
        .rows;
    assert_eq!(view.assertions.total(), 3);
    assert_eq!(docs.len(), 3);
    for (row, (key, source_role, target_role, expected_from, expected_to)) in
        view.assertions().iter().zip([
            ("assertions:part_of", "part", "whole", aviary, veldrix),
            (
                "assertions:located_in",
                "site",
                "enclosure",
                aviary,
                veldrix,
            ),
            ("assertions:owns", "owner", "holding", neralvo, kestrels),
        ])
    {
        assert_eq!(row.roles().len(), 2, "{row:?}");
        let from = row
            .roles()
            .iter()
            .find(|role| role.slot == StructuralSlot::Subject)
            .unwrap();
        let to = row
            .roles()
            .iter()
            .find(|role| role.slot == StructuralSlot::Object)
            .unwrap();
        assert_eq!(from.schema_role.as_deref(), Some(source_role));
        assert_eq!(to.schema_role.as_deref(), Some(target_role));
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
    let mut expected_endpoints = [(aviary, veldrix), (aviary, veldrix), (neralvo, kestrels)];
    document_endpoints.sort_unstable();
    expected_endpoints.sort_unstable();
    assert_eq!(document_endpoints, expected_endpoints);
    server.stop().await;
}

#[tokio::test]
async fn derivations_follow_assertion_lifecycle() {
    let script = Script::new().await;
    script.set(AVIARY_TRANSFER, &aviary_transfer_detections(), |prompt| {
        vec![movement(prompt), ownership(prompt)]
    });
    let dir = tempfile::tempdir().unwrap();
    let (server, mut client, mut events) = script.start(dir.path()).await;
    let memory = encode(&mut client, AVIARY_TRANSFER, Some(aviary_transfer_source())).await;
    let before = settled(&mut client, &mut events, memory).await;
    assert_eq!(assertions(&before).assertions.total(), 2);
    // The movement's destination role cites "aviary", so it is an entity; the
    // uncited "Veldrix" stays a mention.
    let aviary = client.extracted_entity(SPACE, "aviary").await.0;
    assert_eq!(
        assertions(&before).assertions()[0]
            .assertion_id
            .generation()
            .get(),
        1
    );
    let relationships = &before
        .diagnostics
        .as_ref()
        .unwrap()
        .relationships
        .as_ref()
        .unwrap()
        .rows;
    // The movement and the ownership statement.
    assert_eq!(relationships.len(), 2, "{relationships:#?}");
    server.stop().await;
    let (_, records) = support_derived::active_records(dir.path(), SPACE, None);
    let prior_records = dir.path().join("before-replace.redb");
    std::fs::copy(records, &prior_records).unwrap();

    let calls = script.calls();
    script.set(AVIARY_TRANSFER, &[], |_| vec![]);
    let (server, mut client) = script.boot(dir.path()).await;
    let recovered = inspect(&mut client, memory).await;
    assert_eq!(assertions(&recovered), assertions(&before));
    assert_eq!(client.extracted_entity(SPACE, "aviary").await.0, aviary);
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
            .is_some_and(|view| view.assertions.total() == 0)
    })
    .await
    else {
        server.stop().await;
        support_assertions::check_stalled_retry(
            dir.path(),
            &prior_records,
            memory,
            AVIARY_TRANSFER,
        );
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
    script.set(AVIARY_TRANSFER, &aviary_transfer_detections(), |prompt| {
        vec![movement(prompt), ownership(prompt)]
    });
    let mut events = support_derived::Subscription::open(&server, SPACE).await;
    let populated = encode(&mut client, AVIARY_TRANSFER, Some(aviary_transfer_source())).await;
    let populated_inspection = settled(&mut client, &mut events, populated).await;
    assert_eq!(assertions(&populated_inspection).assertions.total(), 2);
    for id in [memory, populated] {
        client.forget(SPACE, "test-reader", id.raw()).await;
        assert_hidden(&mut client, SPACE, id).await;
        support_assertions::forget_hard(&mut client, id).await;
    }
    server.stop().await;
    support_assertions::replay_replacement(
        dir.path(),
        &prior_records,
        memory,
        populated,
        AVIARY_TRANSFER,
    );

    let (server, mut client) = script.boot(dir.path()).await;
    assert_hidden(&mut client, SPACE, memory).await;
    assert_hidden(&mut client, SPACE, populated).await;
    assert_eq!(script.calls(), calls + 2);
    server.stop().await;
}

#[tokio::test]
async fn memory_fields_not_in_text() {
    let script = Script::new().await;
    script.set(AVIARY_TRANSFER, &[], |_| vec![]);
    let dir = tempfile::tempdir().unwrap();
    let (server, mut client, mut events) = script.start(dir.path()).await;
    client.create_space(SIBLING, "test-reader").await;
    let context = aviary_transfer_source();
    let memory = encode(&mut client, AVIARY_TRANSFER, Some(context.clone())).await;
    let inspected = settled(&mut client, &mut events, memory).await;
    assert_eq!(inspected.text, AVIARY_TRANSFER);
    let stored = inspected
        .source_context
        .as_ref()
        .unwrap()
        .validate(AVIARY_TRANSFER)
        .unwrap();
    assert_eq!(stored.creator(), context.creator());
    assert_eq!(stored.audience(), context.audience());
    assert_eq!(stored.source(), context.source());
    assert_eq!(stored.attachments(), context.attachments());
    assert_eq!(stored, context);
    let record = inspected.artifact.record.as_ref().unwrap();
    assert_eq!(record.text_len as usize, AVIARY_TRANSFER.len());
    assert_eq!(record.created_at, context.created_at().map(Into::into));
    assert!(record.ingested_at > 0);
    let memory_terms = &inspected
        .artifact
        .keyword_fields
        .iter()
        .find(|field| field.field == "memory_text")
        .unwrap()
        .terms;
    assert!(
        memory_terms.iter().any(|term| term == "rotor"),
        "{memory_terms:?}"
    );
    assert_hidden(&mut client, SIBLING, memory).await;

    let control = encode(&mut client, AVIARY_TRANSFER, None).await;
    let control = settled(&mut client, &mut events, control).await;
    assert_eq!(control.text, AVIARY_TRANSFER);
    assert_eq!(control.source_context, None);
    let control_record = control.artifact.record.as_ref().unwrap();
    assert_eq!(control_record.created_at, None);
    assert!(control_record.ingested_at >= record.ingested_at);
    assert_eq!(
        inspected.artifact.keyword_fields,
        control.artifact.keyword_fields
    );
    assert_eq!(inspected.artifact.vector, control.artifact.vector);
    // The meaning pairs the declared speaker's name with the text and
    // carries what the attachment is described as, which is part of what the
    // memory says. The stored text and its keyword ranges stay the turn
    // alone, and no other source field (source id or title, media type)
    // reaches any embedded text.
    let speaker = context.creator().unwrap().name();
    let [attachment] = context.attachments() else {
        panic!("the fixture attaches one description");
    };
    let embedded = script.embedding_inputs();
    assert_eq!(
        embedded,
        [
            format!("{speaker}: {AVIARY_TRANSFER}\n{}", attachment.text),
            AVIARY_TRANSFER.to_owned()
        ]
    );
    let source = context.source().unwrap();
    for field in [
        source.id.as_deref().unwrap(),
        source.title.as_deref().unwrap(),
        &*attachment.media_type,
    ] {
        assert!(
            embedded.iter().all(|text| !text.contains(field)),
            "{field} reached an embedded text: {embedded:?}"
        );
    }

    const UTTERANCE: &str = "Maintenance log: Pump P7 shut down.";
    const EVIDENCE: &str = "Pump P7 shut down";
    script.set(UTTERANCE, &[], |_| {
        let mut row = candidate(UTTERANCE, "shut down", AssertionKind::Event);
        row["text"] = json!(EVIDENCE);
        vec![row]
    });
    let memory = encode(&mut client, UTTERANCE, None).await;
    let inspected = settled(&mut client, &mut events, memory).await;
    let [row] = assertions(&inspected).assertions() else {
        panic!("{inspected:?}");
    };
    assert_eq!(inspected.text, UTTERANCE);
    assert_eq!(row.text.as_ref(), EVIDENCE);
    assert_eq!(row.span.slice(&inspected.text).unwrap(), EVIDENCE);
    server.stop().await;
}

fn is_declared(row: &AssertionInspectRow) -> bool {
    row.fallback == AssertionFallbackView::Declared
        && row.predicate.as_ref().is_some_and(|predicate| {
            matches!(predicate.resolution, PredicateResolution::Declared(_))
        })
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

fn wire_fact(quote: &str, base_form: &str, roles: &[(&str, &str)]) -> Value {
    json!({
        "id": null, "quote": quote, "predicate": {"base_form": base_form, "definition": base_form, "symmetric": false},
        "roles": roles.iter().map(|(role, quote)| json!({"role": role, "quote": quote, "description": null})).collect::<Vec<_>>(),
        "circumstances": [], "polarity": "positive", "modality": "actual", "recurrence": "single",
        "property": null,
        "time": {"value": null, "precision": "unknown", "anchor": "time unstated", "quote": null, "rule": null},
        "source": {"who": "unknown creator", "relayed_by": null}, "basis": "stated", "links": [], "value_time": null
    })
}

#[tokio::test]
async fn noun_phrase_decompositions_are_dropped_with_a_typed_receipt() {
    const TEXT: &str = "The patient's left knee is swollen after the fall.";
    let script = Script::new().await;
    script.set(TEXT, &[], |_| {
        let subject = ("subject", "The patient's left knee");
        vec![
            wire_fact(
                "The patient's left knee is swollen",
                "be swollen",
                &[subject],
            ),
            wire_fact(
                "swollen after the fall",
                "follow",
                &[subject, ("object", "the fall")],
            ),
            wire_fact(
                "patient's left knee",
                "have",
                &[("subject", "patient"), ("object", "left knee")],
            ),
            wire_fact(
                "left knee",
                "be part of",
                &[("subject", "left"), ("object", "knee")],
            ),
        ]
    });
    let dir = tempfile::tempdir().unwrap();
    let (server, mut client, mut events) = script.start(dir.path()).await;
    let memory = encode(&mut client, TEXT, None).await;
    let inspected = settled(&mut client, &mut events, memory).await;
    let view = assertions(&inspected);
    assert_eq!(view.assertions.total(), 2, "{view:?}");
    let receipt = view.receipt.as_ref().unwrap();
    let ComposeReceiptView::Completed { outcomes, .. } = &receipt.compose else {
        panic!("{receipt:?}")
    };
    let composed = outcomes.rows();
    assert_eq!(composed.len(), 4);
    for row in &composed[..2] {
        assert_eq!(row.outcome, ComposeDisposition::Decoded);
    }
    for (index, row) in composed.iter().enumerate().skip(2) {
        let refusal = row.outcome.refusal().unwrap();
        assert_eq!(refusal.reason(), ComposeReason::NounPhraseDecomposition);
        assert_eq!(refusal.path().to_string(), format!("facts[{index}].quote"));
    }
    let AdmitReceiptView::Completed { outcomes, .. } = &receipt.admit else {
        panic!("{receipt:?}")
    };
    for row in &outcomes.rows()[2..] {
        assert_eq!(
            row.disposition,
            AdmissionDisposition::Dropped(AdmissionReason::ComposeRejected(
                ComposeReason::NounPhraseDecomposition
            ))
        );
    }
    server.stop().await;
}

#[tokio::test]
async fn a_noun_phrase_relation_between_entities_the_space_knows_stands() {
    const NAMED: &str = "Acme operates flight 12.";
    const LANDED: &str = "Acme flight 12 landed in Oslo.";
    let script = Script::new().await;
    script.set(NAMED, &[], |_| {
        vec![
            wire_fact(
                "Acme operates flight 12",
                "operate",
                &[("subject", "Acme"), ("object", "flight 12")],
            ),
            json!({"name": "Acme", "kind": "organization"}),
            json!({"name": "flight 12", "kind": "thing"}),
        ]
    });
    // No detection and no listed name: only the space's entities name the sides.
    script.set(LANDED, &[], |_| {
        vec![
            wire_fact(
                "Acme flight 12 landed in Oslo",
                "land",
                &[("subject", "Acme flight 12"), ("destination", "Oslo")],
            ),
            wire_fact(
                "Acme flight 12",
                "operate",
                &[("subject", "Acme"), ("object", "flight 12")],
            ),
        ]
    });
    let dir = tempfile::tempdir().unwrap();
    let (server, mut client, mut events) = script.start(dir.path()).await;
    let named = encode(&mut client, NAMED, None).await;
    settled(&mut client, &mut events, named).await;
    let landed = encode(&mut client, LANDED, None).await;
    let inspected = settled(&mut client, &mut events, landed).await;
    let view = assertions(&inspected);
    assert_eq!(view.assertions.total(), 2, "{view:?}");
    let receipt = view.receipt.as_ref().unwrap();
    let ComposeReceiptView::Completed { outcomes, .. } = &receipt.compose else {
        panic!("{receipt:?}")
    };
    assert!(outcomes
        .rows()
        .iter()
        .all(|row| row.outcome == ComposeDisposition::Decoded));
    // "Acme flight 12" states no relation: the composed "operate" is only an association.
    let predicate = view.assertions()[1].predicate.as_ref().unwrap();
    assert_eq!(&*predicate.base_form, "related_to", "{predicate:?}");
    assert_eq!((predicate.text.as_deref(), predicate.span), (None, None));
    server.stop().await;
}

#[tokio::test]
async fn content_an_agreement_commits_to_is_asserted_and_reported_content_stays_nested() {
    const TEXT: &str = "Acme agreed to renew the contract. Mia says Vega will renew the lease.";
    let script = Script::new().await;
    script.set(TEXT, &[], |_| {
        let mut agreed = wire_fact(
            "Acme agreed to renew the contract",
            "agree",
            &[("subject", "Acme")],
        );
        agreed["roles"]
            .as_array_mut()
            .unwrap()
            .push(json!({"role": "content", "quote": "renew the contract", "description": null}));
        agreed["links"] = json!([{"relation": "content", "target": "renewal"}]);
        let mut renewal = wire_fact("renew the contract", "renew", &[("object", "the contract")]);
        renewal["roles"]
            .as_array_mut()
            .unwrap()
            .insert(0, json!({"role": "subject", "value": "Acme"}));
        renewal["id"] = json!("renewal");
        renewal["modality"] = json!("intended");
        let mut says = wire_fact(
            "Mia says Vega will renew the lease",
            "say",
            &[("subject", "Mia")],
        );
        says["roles"].as_array_mut().unwrap().push(
            json!({"role": "content", "quote": "Vega will renew the lease", "description": null}),
        );
        says["links"] = json!([{"relation": "content", "target": "lease"}]);
        let mut lease = wire_fact(
            "Vega will renew the lease",
            "renew",
            &[("subject", "Vega"), ("object", "the lease")],
        );
        lease["id"] = json!("lease");
        lease["modality"] = json!("expected");
        vec![agreed, renewal, says, lease]
    });
    let dir = tempfile::tempdir().unwrap();
    let (server, mut client, mut events) = script.start(dir.path()).await;
    let memory = encode(&mut client, TEXT, None).await;
    let inspected = settled(&mut client, &mut events, memory).await;
    let view = assertions(&inspected);
    let stance: Vec<_> = view
        .assertions()
        .iter()
        .map(|row| (row.text.to_string(), row.modality, row.nested))
        .collect();
    assert_eq!(
        stance,
        [
            (
                "Acme agreed to renew the contract".to_owned(),
                Modality::Actual,
                false
            ),
            ("renew the contract".to_owned(), Modality::Intended, false),
            (
                "Mia says Vega will renew the lease".to_owned(),
                Modality::Actual,
                false
            ),
            (
                "Vega will renew the lease".to_owned(),
                Modality::Expected,
                true
            ),
        ],
        "{view:?}"
    );
    server.stop().await;
}
