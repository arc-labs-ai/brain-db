use std::sync::Arc;
use std::time::{Duration, Instant};

use brain_core::nodes::assertion_derivation::{
    AdmissionDiagnosticKind, AssertionSchema, CandidateEntityRef, CandidateOutcome, CandidateSlot,
    CandidateSourceRole, ComposeLimits, ComposedAssertions, DetectedMatch, DetectionLabel,
    DetectionLabelGroup, DetectionLabelId, LabelGroupKind, SchemaGenerationId, SchemaViewLimits,
};
use brain_core::nodes::{
    AssertionTimeBound, AttributionBasis, CreatedAt, Modality, SourceContext, SourceContextParts,
    SourceIdentity, Zone,
};
use brain_core::time::{Span, TimePoint, TimePrecision, ZoneOffset};
use brain_core::MemoryId;
use brain_extractors::framework::assertion_stages::{
    compose_windows, ComposeInput, ComposeStageLimits, ComposeWindowLimits, DetectInput,
    DetectLimits,
};
use brain_extractors::llm::LlmComposer;
use brain_llm::{client::LlmFuture, FixedResolver, LlmClient, LlmRequest, LlmResponse};
use serde_json::{json, Value};

struct Script {
    text: String,
    payload: String,
}

impl LlmClient for Script {
    fn complete(&self, request: LlmRequest) -> LlmFuture<'_> {
        Box::pin(async move {
            let [memory, task] = request.messages.as_slice() else {
                panic!("expected memory and task")
            };
            let memory: Value = serde_json::from_str(&memory.content).unwrap();
            let task: Value = serde_json::from_str(&task.content).unwrap();
            assert_eq!(memory["text"], self.text);
            assert_eq!(memory["creator"], "Zoë");
            assert_eq!(memory["created_at"], "2023-11-14T22:13:20+00:00");
            let structured = request.response_schema.unwrap();
            assert_eq!(structured["type"], "object");
            Ok(LlmResponse {
                content: if task["target_mentions"].is_array() {
                    r#"{"assertions":[]}"#.into()
                } else {
                    self.payload.clone()
                },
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
        "recorded-compose"
    }

    fn model_id_hash(&self) -> u64 {
        brain_llm::client::model_id_hash(self.model())
    }
}

fn extract(text: &str, detections: &[&str], assertions: Vec<Value>) -> ComposedAssertions {
    let created_at = CreatedAt::new(
        TimePoint::Instant(1_700_000_000_000_000_000),
        TimePrecision::Second,
        Some(Zone::Offset(ZoneOffset::UTC)),
    )
    .unwrap();
    let source = SourceContext::new(
        SourceContextParts {
            created_at: Some(created_at),
            creator: Some(SourceIdentity::new("Zoë".into()).unwrap()),
            submitter: None,
            audience: Vec::new(),
            source: None,
            attachments: Vec::new(),
            lang: None,
            region: None,
            segments: Vec::new(),
        },
        text,
    )
    .unwrap();
    let schema = AssertionSchema::new(
        SchemaGenerationId::from_bytes([1; 32]),
        Box::new([DetectionLabelGroup {
            key: "referents".into(),
            kind: LabelGroupKind::Entity,
            labels: Box::new([DetectionLabel {
                id: DetectionLabelId(0),
                key: "person".into(),
                prompt: "named person".into(),
                entity_type: None,
            }]),
        }]),
        Box::default(),
        SchemaViewLimits {
            max_entries: 16,
            max_text_bytes: 2048,
        },
    )
    .unwrap();
    let deadline = Instant::now() + Duration::from_secs(30);
    let matches = detections
        .iter()
        .map(|quote| {
            let start = text.find(quote).unwrap();
            DetectedMatch {
                label: DetectionLabelId(0),
                span: Span::new(start as u32, (start + quote.len()) as u32).unwrap(),
                score: 0.9,
            }
        })
        .collect();
    let findings = DetectInput {
        memory_id: MemoryId::NULL,
        text,
        schema: &schema,
        deadline,
        limits: DetectLimits {
            max_group_windows: 1,
            max_findings: 16,
        },
    }
    .complete(matches)
    .unwrap();
    let input = ComposeInput::new(
        text,
        brain_extractors::framework::assertion_stages::MemoryOrigin {
            source: Some(&source),
            ingested_at: brain_core::nodes::IngestedAt::from_commit_clock(0),
            known: brain_core::nodes::KnownProperties::none(),
            relations: brain_core::nodes::KnownRelations::none(),
            entities: brain_core::nodes::KnownEntities::none(),
            preceding: brain_core::nodes::PrecedingTurns::none(),
        },
        &findings,
        &schema,
        deadline,
        ComposeStageLimits {
            max_document_bytes: 8192,
            candidates: ComposeLimits {
                max_candidates: 12,
                max_roles: 64,
            },
        },
    )
    .unwrap();
    let resolver = FixedResolver::new(Arc::new(Script {
        text: text.into(),
        payload: json!({"assertions": assertions}).to_string(),
    }));
    let composer = LlmComposer::new(&resolver, "fixture", None);
    futures_lite::future::block_on(compose_windows(
        &composer,
        input,
        ComposeWindowLimits::for_prompt(4096, 1),
        Duration::from_secs(30),
        |_| std::future::pending(),
    ))
    .unwrap()
    .into_value()
}

fn fact(quote: &str, who: &str) -> Value {
    json!({
        "id": null, "quote": quote, "predicate": {"base_form": "catalogue", "definition": "record in a catalogue", "symmetric": false},
        "roles": [], "circumstances": [], "polarity": "positive", "modality": "actual", "recurrence": "single", "property": null,
        "time": {"value": null, "precision": "unknown", "anchor": "time unstated", "quote": null, "rule": null},
        "source": {"who": who, "relayed_by": null}, "basis": "stated", "links": [], "value_time": null,
    })
}

#[test]
fn quote_evidence_preserves_actor_reporter_and_event_time() {
    let text = "Zoë says Alice catalogued amber in Lyon yesterday.";
    let mut row = fact(text, "Alice");
    row["source"]["relayed_by"] = json!("Zoë");
    row["roles"] = json!([{"role": "subject", "quote": "Alice", "description": null}, {"role": "object", "quote": "amber", "description": null}]);
    row["circumstances"] = json!([{"kind": "location", "quote": "Lyon"}]);
    row["time"] = json!({"value": "2023-11-13", "precision": "day", "anchor": "relative to creation", "quote": "yesterday", "rule": null});
    let records = extract(text, &["Alice", "Lyon"], vec![row]);
    let CandidateOutcome::Decoded(candidate) = &records.as_slice()[0].outcome else {
        panic!("{records:?}")
    };
    assert_eq!(candidate.parts().modality, Modality::Actual);
    assert_eq!(
        candidate.parts().attribution[0].basis,
        AttributionBasis::Stated
    );
    assert_eq!(
        candidate.parts().attribution[1].basis,
        AttributionBasis::Reported
    );
    assert!(matches!(
        candidate.parts().roles[0].value(),
        CandidateSlot::Entity(_)
    ));
    assert!(matches!(
        candidate.parts().roles[1].value(),
        CandidateSlot::Literal { .. }
    ));
    let CandidateSlot::Time(time) = candidate.parts().circumstances[1].value() else {
        panic!()
    };
    assert_eq!(time.value().text(), Some("yesterday"));
    assert_eq!(
        time.value().resolve(|_| None).start(),
        AssertionTimeBound::Known(TimePoint::Instant(1_699_833_600_000_000_000))
    );
}

#[test]
fn missing_role_quote_preserves_its_receipt_when_duplicate_facts_merge() {
    let text = "Alice catalogued amber.";
    let valid = fact(text, "Zoë");
    let mut invalid = valid.clone();
    invalid["roles"] = json!([{"role": "object", "quote": "jade", "description": null}]);
    let records = extract(text, &["Alice"], vec![valid, invalid]);
    assert!(matches!(
        records.as_slice()[0].outcome,
        CandidateOutcome::Decoded(_)
    ));
    assert_eq!(records.as_slice().len(), 1);
    assert_eq!(records.diagnostics().len(), 1);
    let receipt = records.diagnostics()[0];
    assert_eq!(receipt.ordinal, records.as_slice()[0].ordinal);
    assert_eq!(receipt.kind, AdmissionDiagnosticKind::SlotQuoteNotFound);
    assert_eq!(receipt.path.unwrap().to_string(), "facts[1].roles[0].quote");
}

#[test]
fn resolved_creator_and_narrated_actor_ground_independently() {
    let text = "I catalogued amber. Alice catalogued jade.";
    let mut first = fact("I catalogued amber.", "Zoë");
    let mut second = fact("Alice catalogued jade.", "Zoë");
    first["roles"] = json!([{"role": "subject", "value": "Zoë"}]);
    second["roles"] = json!([{"role": "subject", "quote": "Alice", "description": null}]);
    let records = extract(text, &["Alice"], vec![first, second]);
    let CandidateOutcome::Decoded(first) = &records.as_slice()[0].outcome else {
        panic!()
    };
    let CandidateOutcome::Decoded(second) = &records.as_slice()[1].outcome else {
        panic!()
    };
    assert!(
        matches!(first.parts().roles[0].value(), CandidateSlot::Entity(entity)
        if entity.reference == CandidateEntityRef::Source(CandidateSourceRole::Creator))
    );
    assert!(
        matches!(second.parts().roles[0].value(), CandidateSlot::Entity(entity)
        if matches!(entity.reference, CandidateEntityRef::Finding(_)))
    );
}
