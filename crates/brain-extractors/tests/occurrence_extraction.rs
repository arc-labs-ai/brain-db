use std::sync::Arc;
use std::time::{Duration, Instant};

use brain_core::nodes::assertion::{AssertionLiteral, FactType, Modality, SlotRole, SourceRole};
use brain_core::nodes::assertion_derivation::{
    AssertionCandidate, AssertionSchema, CandidateOutcome, CandidateSlot, ComposeLimits,
    ComposeReason, ComposedAssertions, DetectedMatch, DetectedSpans, DetectionLabel,
    DetectionLabelGroup, DetectionLabelId, LabelGroupKind, ProposedTime, ProposedTimeUse,
    SchemaGenerationId, SchemaViewLimits,
};
use brain_core::nodes::source_context::{SourceContext, SourceIdentity};
use brain_core::time::{
    resolve, Alignment, Bound, Direction, EventTime, RelativeAnchor, SourceTime, Span, TimeAnchor,
    TimeInterval, TimePoint, TimePrecision, TimeUnit, ZoneOffset,
};
use brain_core::{EntityTypeId, MemoryId};
use brain_extractors::framework::assertion_stages::{
    ComposeInput, ComposePort, ComposeStageLimits, DetectInput, DetectLimits,
};
use brain_extractors::llm::LlmComposer;
use brain_llm::{client::LlmFuture, FixedResolver, LlmClient, LlmRequest, LlmResponse};
use serde_json::{json, Value};

const TURN: &str = "Zoë says Alice catalogued amber in Lyon. Alice plans to catalogue jade. Alice has catalogued for 5 years. Yesterday, too.";
const ANCHOR: i128 = 1_700_000_000_000_000_000;
const SAID_AT: SourceTime = SourceTime::Instant {
    nanos: ANCHOR,
    precision: TimePrecision::Nanos,
    zone: Some(ZoneOffset::UTC),
};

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
            assert_eq!(prompt["source"], json!(self.source));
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

fn source(speaker: Option<&str>) -> SourceContext {
    SourceContext::new(
        Some(SAID_AT),
        None,
        speaker.map(|name| SourceIdentity::new(name.to_owned()).expect("fixture speaker")),
        None,
        None,
        Vec::new(),
    )
    .expect("fixture source context")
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
    let response = json!({ "candidates": candidates });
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

fn record(
    turn: &str,
    evidence: &str,
    fact_type: FactType,
    modality: Modality,
    roles: &[Value],
) -> Value {
    let citation = json!({ "span": span(turn, evidence) });
    json!({
        "evidence": [citation],
        "reporter": null,
        "predicate_id": null,
        "predicate_surface": citation,
        "fact_type": fact_type,
        "modality": modality,
        "polarity": "affirmed",
        "roles": roles,
        "times": [],
        "quantities": []
    })
}

fn decoded(composed: &ComposedAssertions, ordinal: usize) -> &AssertionCandidate {
    let row = &composed.as_slice()[ordinal];
    assert_eq!(usize::try_from(row.ordinal).unwrap(), ordinal);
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

fn event_time(candidate: &AssertionCandidate, source: &SourceContext) -> EventTime {
    let [ProposedTime::Expression {
        expression,
        use_as: ProposedTimeUse::Event,
        ..
    }] = candidate.times()
    else {
        panic!("missing event time expression");
    };
    resolve(expression, source.said_at().expect("fixture said-at"), None)
}

#[test]
fn extractor_role_time_attribution() {
    let narrated = "Zoë says Alice catalogued amber in Lyon.";
    let mut report = record(
        TURN,
        narrated,
        FactType::Event,
        Modality::Actual,
        &[
            json!({ "role": 0, "value": { "span_id": 1 } }),
            json!({ "role": 1, "value": { "literal": {
                "citation": { "span": span(TURN, "amber") },
                "value": AssertionLiteral::Text
            } } }),
            json!({ "role": 2, "value": { "span_id": 2 } }),
        ],
    );
    report["reporter"] = json!({ "span_id": 0 });
    let planned = "Alice plans to catalogue jade.";
    let continuing = "Alice has catalogued for 5 years.";
    let plan = record(
        TURN,
        planned,
        FactType::Event,
        Modality::Planned,
        &[json!({ "role": 0, "value": { "span_id": 3 } })],
    );
    let mut duration = record(
        TURN,
        continuing,
        FactType::State,
        Modality::Actual,
        &[json!({ "role": 0, "value": { "span_id": 4 } })],
    );
    duration["times"] = json!([{ "relative": {
        "anchor": RelativeAnchor::SaidAt, "offset": 0, "unit": TimeUnit::Year,
        "align": Alignment::None, "direction": Direction::Within,
        "extent": { "duration": { "amount": 5, "unit": TimeUnit::Year } },
        "approximate": false, "use_as": "event", "quote": { "span": span(TURN, "5 years") }
    } }]);
    let mut elliptical = record(
        TURN,
        "Yesterday, too.",
        FactType::Event,
        Modality::Actual,
        &[],
    );
    elliptical["times"] = json!([{ "relative": {
        "anchor": RelativeAnchor::SaidAt, "offset": 1, "unit": TimeUnit::Day,
        "align": Alignment::None, "direction": Direction::Past, "extent": "point",
        "approximate": false, "use_as": "event", "quote": { "span": span(TURN, "Yesterday") }
    } }]);

    let source = source(None);
    let (records, findings) = extract(
        TURN,
        &source,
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
        report.evidence()[0].verify(&findings, TURN).unwrap().text(),
        narrated
    );
    assert_eq!(report.modality(), Modality::Actual);
    assert_eq!(
        cited_text(report.reporter().expect("reporter"), &findings, TURN),
        "Zoë"
    );
    let roles: Vec<_> = report
        .roles()
        .iter()
        .map(|role| {
            (
                role.role.ordinal(),
                cited_text(&role.value, &findings, TURN),
            )
        })
        .collect();
    assert_eq!(roles, [(0, "Alice"), (1, "amber"), (2, "Lyon")]);

    let plan = decoded(&records, 1);
    assert_eq!(plan.fact_type(), FactType::Event);
    assert_eq!(plan.modality(), Modality::Planned);
    for ordinal in [1, 2] {
        let [actor] = decoded(&records, ordinal).roles() else {
            panic!("candidate must have one actor");
        };
        assert_eq!(actor.role, SlotRole::new(0));
        assert_eq!(cited_text(&actor.value, &findings, TURN), "Alice");
    }
    for (ordinal, quote, precision, start, end) in [
        (
            2,
            "5 years",
            TimePrecision::Year,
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
        assert_eq!(
            event_time(decoded(&records, ordinal), &source),
            EventTime::Resolved {
                interval: TimeInterval::new(
                    Bound::Closed(TimePoint::Instant(start)),
                    Bound::Closed(TimePoint::Instant(end)),
                )
                .unwrap(),
                precision,
                approximate: false,
                quote: span(TURN, quote),
                anchor: TimeAnchor::SaidAt,
            },
        );
    }
}

fn actor_span(clause: &str) -> Span {
    let start = span(TURN, clause).start();
    let actor = span(clause, "Alice");
    Span::new(start + actor.start(), start + actor.end()).expect("actor citation")
}

#[test]
fn occurrence_invalid_role_span() {
    let valid = record(
        TURN,
        "Alice catalogued amber",
        FactType::Event,
        Modality::Actual,
        &[json!({ "role": 0, "value": { "span_id": 0 } })],
    );
    let mut invalid = valid.clone();
    invalid["roles"]
        .as_array_mut()
        .unwrap()
        .push(json!({ "role": 2, "value": { "unresolved": {
        "citation": { "span": { "start": 0, "end": 0 } }
    } } }));
    let (records, findings) = extract(
        TURN,
        &source(None),
        &[span(TURN, "Alice")],
        vec![valid, invalid],
    );
    assert_eq!(records.as_slice().len(), 2);
    let [actor] = decoded(&records, 0).roles() else {
        panic!("the valid candidate has one actor");
    };
    assert_eq!(actor.role, SlotRole::new(0));
    assert_eq!(cited_text(&actor.value, &findings, TURN), "Alice");
    assert_eq!(records.as_slice()[1].ordinal, 1);
    assert_eq!(
        records.as_slice()[1].outcome,
        CandidateOutcome::Rejected(ComposeReason::MalformedCandidate)
    );
}

#[test]
fn occurrence_unresolved_time_reference() {
    let mut assertion = record(
        TURN,
        "Yesterday, too.",
        FactType::Event,
        Modality::Actual,
        &[],
    );
    let quote_span = span(TURN, "Yesterday");
    assertion["times"] = json!([{ "unanchored": { "quote": { "span": quote_span } } }]);
    let (records, findings) = extract(TURN, &source(None), &[], vec![assertion]);
    assert_eq!(records.as_slice().len(), 1);
    let [ProposedTime::Unanchored { quote }] = decoded(&records, 0).times() else {
        panic!("expected a cited expression with no anchor");
    };
    assert_eq!(quote.verify(&findings, TURN).unwrap().text(), "Yesterday");
}

#[test]
fn extraction_binds_turn_speaker_without_replacing_narrated_actor() {
    let turn = "I catalogued amber. Alice catalogued jade.";
    let source = source(Some("zoë"));
    let speaker = json!({ "source_role": "speaker" });
    let mut first = record(
        turn,
        "I catalogued amber",
        FactType::Event,
        Modality::Actual,
        &[json!({ "role": 0, "value": speaker })],
    );
    first["reporter"] = speaker.clone();
    let mut second = record(
        turn,
        "Alice catalogued jade",
        FactType::Event,
        Modality::Actual,
        &[json!({ "role": 0, "value": { "span_id": 0 } })],
    );
    second["reporter"] = speaker;

    let (records, findings) = extract(turn, &source, &[span(turn, "Alice")], vec![first, second]);
    assert_eq!(records.as_slice().len(), 2);
    let first = decoded(&records, 0);
    let second = decoded(&records, 1);
    let speaker = CandidateSlot::SourceRole(SourceRole::Speaker);
    assert_eq!(source.speaker().unwrap().name(), "zoë");
    assert_eq!(first.reporter(), Some(&speaker));
    assert_eq!(second.reporter(), Some(&speaker));
    assert_eq!(first.roles()[0].role, SlotRole::new(0));
    assert_eq!(first.roles()[0].value, speaker);
    assert_eq!(second.roles()[0].role, SlotRole::new(0));
    assert_eq!(
        cited_text(&second.roles()[0].value, &findings, turn),
        "Alice"
    );
}
