use std::sync::Arc;
use std::time::{Duration, Instant};

use brain_core::nodes::assertion_derivation::{
    AssertionCandidate, AssertionSchema, CandidateAttributionAgent, CandidateEntity,
    CandidateEntityRef, CandidateOutcome, CandidateSlot, CandidateSourceRole, ComposeLimits,
    ComposeReason, ComposedAssertions, DetectedMatch, DetectedSpans, DetectionLabel,
    DetectionLabelGroup, DetectionLabelId, LabelGroupKind, ProposedTime, SchemaGenerationId,
    SchemaViewLimits,
};
use brain_core::nodes::source_context::SourceIdentity;
use brain_core::nodes::{
    AssertionKind, AssertionTimeBound, Attachment, CreatedAt, Modality, SourceContext,
    SourceContextParts, StructuralSlot, Zone,
};
use brain_core::time::{Span, TimePoint, TimePrecision, ZoneOffset};
use brain_core::{EntityTypeId, MemoryId};
use brain_extractors::framework::assertion_stages::{
    ComposeInput, ComposePort, ComposeStageLimits, DetectInput, DetectLimits,
};
use brain_extractors::llm::LlmComposer;
use brain_llm::{client::LlmFuture, FixedResolver, LlmClient, LlmRequest, LlmResponse};
use serde_json::{json, Value};

const TURN: &str = "Zoë says Alice catalogued amber in Lyon. Alice plans to catalogue jade. Alice has catalogued for 5 years. Yesterday, too.";
const ANCHOR: i128 = 1_700_000_000_000_000_000;

struct Response {
    content: String,
    utterance: String,
    source: SourceContext,
}

impl LlmClient for Response {
    fn complete<'a>(&'a self, request: LlmRequest) -> LlmFuture<'a> {
        Box::pin(async move {
            let [message] = request.messages.as_slice() else {
                panic!("composer must send one utterance");
            };
            let prompt: Value = serde_json::from_str(&message.content).expect("compose prompt");
            assert_eq!(prompt["utterance"], self.utterance);
            assert_eq!(
                prompt["source"],
                json!({
                    "created_at": {
                        "value": {"unix_nanos": ANCHOR.to_string()},
                        "precision": TimePrecision::Nanos,
                        "zone": {"offset_seconds": 0},
                    },
                    "creator": self.source.creator(),
                    "submitter": null,
                    "audience": [],
                    "source": null,
                    "attachments": [],
                    "lang": null,
                    "region": null,
                    "segments": [],
                })
            );
            Ok(LlmResponse {
                content: self.content.clone(),
                truncated: false,
                tokens_in: 1,
                tokens_out: 1,
                cache_creation_input_tokens: 0,
                cache_read_input_tokens: 0,
                cost_micro_usd: 0,
                model_version: self.model().into(),
            })
        })
    }

    fn model(&self) -> &str {
        "fixture-chat"
    }

    fn model_id_hash(&self) -> u64 {
        brain_llm::client::model_id_hash(self.model())
    }
}

fn source(turn: &str, creator: Option<&str>) -> SourceContext {
    SourceContext::new(
        SourceContextParts {
            created_at: Some(
                CreatedAt::new(
                    TimePoint::Instant(ANCHOR),
                    TimePrecision::Nanos,
                    Some(Zone::Offset(ZoneOffset::UTC)),
                )
                .unwrap(),
            ),
            creator: creator.map(|name| SourceIdentity::new(name.to_owned()).unwrap()),
            submitter: None,
            audience: Vec::new(),
            source: None,
            attachments: Vec::<Attachment>::new(),
            lang: None,
            region: None,
            segments: Vec::new(),
        },
        turn,
    )
    .unwrap()
}

fn extract(
    turn: &str,
    source: &SourceContext,
    entity_spans: &[Span],
    candidates: Vec<Value>,
) -> (ComposedAssertions, DetectedSpans) {
    let schema = AssertionSchema::new(
        SchemaGenerationId::from_bytes([3; 32]),
        Box::new([DetectionLabelGroup {
            key: "fixture:referents".into(),
            kind: LabelGroupKind::Entity,
            labels: Box::new([DetectionLabel {
                id: DetectionLabelId(0),
                key: "fixture:referent".into(),
                prompt: "named referent".into(),
                entity_type: Some(EntityTypeId::from(1)),
            }]),
        }]),
        Box::new([]),
        SchemaViewLimits {
            max_entries: 8,
            max_text_bytes: 128,
        },
    )
    .expect("fixture schema");
    let deadline = Instant::now() + Duration::from_secs(5);
    let label = schema.detection_labels().groups()[0].labels[0].id;
    let findings = DetectInput {
        memory_id: MemoryId::pack(0, 1, 0),
        text: turn,
        schema: &schema,
        deadline,
        limits: DetectLimits {
            max_group_windows: 1,
            max_findings: 16,
        },
    }
    .complete(
        entity_spans
            .iter()
            .map(|&span| DetectedMatch {
                label,
                span,
                score: 1.0,
            })
            .collect(),
    )
    .expect("checked fixture findings");
    let input = ComposeInput::new(
        turn,
        Some(source),
        &findings,
        &schema,
        deadline,
        ComposeStageLimits {
            max_document_bytes: 16_384,
            candidates: ComposeLimits {
                max_candidates: 8,
                max_roles: 16,
            },
        },
    )
    .expect("compose input");
    let response = json!({ "candidates": candidates.into_iter().enumerate().map(|(index, mut candidate)| {
        candidate["id"] = json!(index + 1);
        candidate["schema_generation"] = json!("03".repeat(32));
        candidate
    }).collect::<Vec<_>>() });
    let resolver = FixedResolver::new(Arc::new(Response {
        content: response.to_string(),
        utterance: turn.to_owned(),
        source: source.clone(),
    }));
    let composer = LlmComposer::new(&resolver, "fixture", None);
    let composed = futures_lite::future::block_on(composer.compose(input)).expect("compose");
    (composed.into_value(), findings.into_value())
}

fn span(turn: &str, quote: &str) -> Span {
    let start = turn.find(quote).expect("quote in fixture");
    Span::new(
        u32::try_from(start).unwrap(),
        u32::try_from(start + quote.len()).unwrap(),
    )
    .expect("nonempty fixture quote")
}

fn record(turn: &str, evidence: &str, kind: &str, modality: &str, roles: &[Value]) -> Value {
    json!({
        "text": evidence,
        "span": { "span": span(turn, evidence) },
        "kind": kind,
        "predicate": {
            "base_form": "catalogue", "definition": "record items in a catalogue",
            "text": null, "span": null, "lang": "en", "resolution": "open"
        },
        "roles": roles,
        "circumstances": [],
        "polarity": "positive",
        "modality": modality,
        "recurrence": "single",
        "attribution": [],
        "links": [],
        "nested": false
    })
}

fn entity(slot: &str, finding: u32) -> Value {
    json!({"slot": slot, "value": {"entity": {"span_id": finding}}})
}

fn time(quote: &str, value: Option<&str>, precision: &str) -> Value {
    json!({"slot": "time", "value": {"time": {
        "text": quote, "span": {"span": span(TURN, quote)}, "value": value, "precision": precision,
        "zone": {"offset": "+00:00"}, "approximate": false, "anchor": null
    }}})
}

fn decoded(composed: &ComposedAssertions, ordinal: usize) -> &AssertionCandidate {
    let row = &composed.as_slice()[ordinal];
    assert_eq!(usize::try_from(row.ordinal).unwrap(), ordinal + 1);
    let CandidateOutcome::Decoded(candidate) = &row.outcome else {
        panic!("candidate refused: {:?}", row.outcome);
    };
    candidate
}

fn cited_text<'a>(slot: &CandidateSlot, findings: &DetectedSpans, turn: &'a str) -> &'a str {
    let citation = slot.citation().expect("cited slot");
    let span = citation
        .verify(findings, turn)
        .expect("valid citation")
        .span();
    span.slice(turn).expect("cited source bytes")
}

fn candidate_time(candidate: &AssertionCandidate) -> &ProposedTime {
    let [circumstance] = candidate.parts().circumstances.as_slice() else {
        panic!("missing time circumstance");
    };
    let CandidateSlot::Time(time) = circumstance.value() else {
        panic!("missing parsed time");
    };
    time
}

#[test]
fn extractor_role_time_attribution() {
    let narrated = "Zoë says Alice catalogued amber in Lyon.";
    let planned = "Alice plans to catalogue jade.";
    let continuing = "Alice has catalogued for 5 years.";
    let mut report = record(
        TURN,
        narrated,
        "event",
        "actual",
        &[
            entity("subject", 1),
            json!({"slot": "object", "value": {"literal": {
                "text": "amber", "citation": {"span": span(TURN, "amber")}
            }}}),
        ],
    );
    report["attribution"] = json!([{"agent": {"entity": {"span_id": 0}}, "basis": "reported", "span": {"span": span(TURN, "Zoë")}}]);
    report["circumstances"] = json!([entity("location", 2)]);
    let plan = record(TURN, planned, "event", "intended", &[entity("subject", 3)]);
    let mut duration = record(TURN, continuing, "state", "actual", &[entity("subject", 4)]);
    duration["circumstances"] = json!([time(
        "5 years",
        Some("2018-11-14T22:13:20/2023-11-14T22:13:19"),
        "second"
    )]);
    let mut elliptical = record(TURN, "Yesterday, too.", "event", "actual", &[]);
    elliptical["circumstances"] = json!([time("Yesterday", Some("2023-11-13"), "day")]);

    let (records, findings) = extract(
        TURN,
        &source(TURN, None),
        &[
            span(TURN, "Zoë"),
            span(TURN, "Alice"),
            span(TURN, "Lyon"),
            actor_span(planned),
            actor_span(continuing),
        ],
        vec![report, plan, duration, elliptical],
    );
    assert_eq!(records.as_slice().len(), 4);
    let report = decoded(&records, 0);
    assert_eq!(
        report.parts().span.verify(&findings, TURN).unwrap().text(),
        narrated
    );
    assert_eq!(report.parts().modality, Modality::Actual);
    let [step] = report.parts().attribution.as_slice() else {
        panic!("one attribution step")
    };
    assert_eq!(
        step.span.unwrap().verify(&findings, TURN).unwrap().text(),
        "Zoë"
    );
    let roles = report
        .fields()
        .map(|role| (role.slot(), cited_text(role.value(), &findings, TURN)))
        .collect::<Vec<_>>();
    assert_eq!(
        roles,
        [
            (StructuralSlot::Subject, "Alice"),
            (StructuralSlot::Object, "amber"),
            (StructuralSlot::Location, "Lyon")
        ]
    );
    assert_eq!(decoded(&records, 1).parts().kind, AssertionKind::Event);
    assert_eq!(decoded(&records, 1).parts().modality, Modality::Intended);
    for ordinal in [1, 2] {
        let [actor] = decoded(&records, ordinal).parts().roles.as_slice() else {
            panic!("one actor")
        };
        assert_eq!(actor.slot(), StructuralSlot::Subject);
        assert_eq!(cited_text(actor.value(), &findings, TURN), "Alice");
    }
    for (ordinal, quote, precision, start, end) in [
        (
            2,
            "5 years",
            TimePrecision::Second,
            1_542_233_600_000_000_000,
            ANCHOR,
        ),
        (
            3,
            "Yesterday",
            TimePrecision::Day,
            1_699_833_600_000_000_000,
            1_699_920_000_000_000_000,
        ),
    ] {
        let time = candidate_time(decoded(&records, ordinal));
        assert_eq!(time.value().precision(), precision);
        assert_eq!(
            time.citation()
                .unwrap()
                .verify(&findings, TURN)
                .unwrap()
                .text(),
            quote
        );
        let bounds = time.value().resolve(|_| None);
        assert_eq!(
            bounds.start(),
            AssertionTimeBound::Known(TimePoint::Instant(start))
        );
        assert_eq!(
            bounds.end(),
            AssertionTimeBound::Known(TimePoint::Instant(end))
        );
    }
}

fn actor_span(clause: &str) -> Span {
    let start = span(TURN, clause).start();
    let actor = span(clause, "Alice");
    Span::new(start + actor.start(), start + actor.end()).unwrap()
}

#[test]
fn occurrence_invalid_role_span() {
    let valid = record(
        TURN,
        "Alice catalogued amber",
        "event",
        "actual",
        &[entity("subject", 0)],
    );
    let mut invalid = valid.clone();
    invalid["roles"]
        .as_array_mut()
        .unwrap()
        .push(json!({"slot": "object", "value": {"literal": {
            "text": "amber", "citation": {"span": {"start": 0, "end": 0}}
        }}}));
    let (records, findings) = extract(
        TURN,
        &source(TURN, None),
        &[span(TURN, "Alice")],
        vec![valid, invalid],
    );
    assert_eq!(records.as_slice().len(), 2);
    let [actor] = decoded(&records, 0).parts().roles.as_slice() else {
        panic!("one actor")
    };
    assert_eq!(actor.slot(), StructuralSlot::Subject);
    assert_eq!(cited_text(actor.value(), &findings, TURN), "Alice");
    assert_eq!(records.as_slice()[1].ordinal, 2);
    assert!(matches!(
        records.as_slice()[1].outcome,
        CandidateOutcome::Rejected(ComposeReason::InvalidSlot | ComposeReason::MalformedCitation)
    ));
}

#[test]
fn occurrence_unresolved_time_reference() {
    let mut assertion = record(TURN, "Yesterday, too.", "event", "actual", &[]);
    assertion["circumstances"] = json!([time("Yesterday", None, "day")]);
    let (records, findings) = extract(TURN, &source(TURN, None), &[], vec![assertion]);
    assert_eq!(records.as_slice().len(), 1);
    let time = candidate_time(decoded(&records, 0));
    assert_eq!(
        time.citation()
            .unwrap()
            .verify(&findings, TURN)
            .unwrap()
            .text(),
        "Yesterday"
    );
    assert_eq!(
        time.value().resolve(|_| None).start(),
        AssertionTimeBound::Unresolved
    );
}

#[test]
fn extraction_binds_turn_speaker_without_replacing_narrated_actor() {
    let turn = "I catalogued amber. Alice catalogued jade.";
    let source = source(turn, Some("zoë"));
    let mut first = record(
        turn,
        "I catalogued amber",
        "event",
        "actual",
        &[json!({"slot": "subject", "value": {"entity": "creator"}})],
    );
    let mut second = record(
        turn,
        "Alice catalogued jade",
        "event",
        "actual",
        &[entity("subject", 0)],
    );
    for row in [&mut first, &mut second] {
        row["attribution"] = json!([{"agent": "creator", "basis": "reported", "span": null}]);
    }
    let (records, findings) = extract(turn, &source, &[span(turn, "Alice")], vec![first, second]);
    assert_eq!(records.as_slice().len(), 2);
    let first = decoded(&records, 0);
    let second = decoded(&records, 1);
    assert_eq!(source.creator().unwrap().name(), "zoë");
    assert_eq!(
        first.parts().attribution[0].agent,
        CandidateAttributionAgent::Source(CandidateSourceRole::Creator)
    );
    assert_eq!(
        second.parts().attribution[0].agent,
        CandidateAttributionAgent::Source(CandidateSourceRole::Creator)
    );
    assert_eq!(first.parts().roles[0].slot(), StructuralSlot::Subject);
    assert!(matches!(
        first.parts().roles[0].value(),
        CandidateSlot::Entity(CandidateEntity {
            reference: CandidateEntityRef::Source(CandidateSourceRole::Creator),
            ..
        })
    ));
    assert_eq!(second.parts().roles[0].slot(), StructuralSlot::Subject);
    assert_eq!(
        cited_text(second.parts().roles[0].value(), &findings, turn),
        "Alice"
    );
}
