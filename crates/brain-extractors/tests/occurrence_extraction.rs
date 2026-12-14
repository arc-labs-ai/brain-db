use std::sync::Arc;
use std::time::Duration;

use brain_core::{ExtractorId, Memory, MemoryId, MemoryKind, Salience, SessionId, SpaceId};
use brain_extractors::framework::extractor::{ExtractionContext, ExtractionStatus, Extractor};
use brain_extractors::{ExtractedItem, ExtractorRegistry, LlmExtractor};
use brain_llm::{client::LlmFuture, LlmClient, LlmRequest, LlmResponse};
use brain_metadata::{
    OccurrenceAssertion, OccurrenceKind, OccurrenceModality, OccurrenceRole, PlanStatus,
    TemporalKind, TimePrecision,
};
use brain_protocol::schema::{ExtractorField, ExtractorTarget, SchemaItem};
use serde_json::{json, Value};

const TURN: &str = "Zoë says Alice catalogued amber in Lyon. Alice plans to catalogue jade. Alice has catalogued for 5 years. Yesterday, too.";
const ANCHOR: u64 = 1_700_000_000_000_000_000;
const FIVE_YEARS_SECONDS: i64 = 157_680_000;

struct Response(String);

impl LlmClient for Response {
    fn complete<'a>(&'a self, _: LlmRequest) -> LlmFuture<'a> {
        Box::pin(async {
            Ok(LlmResponse {
                content: self.0.clone(),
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

fn extract(records: Vec<Value>) -> Vec<OccurrenceAssertion> {
    extract_turn(TURN, None, records)
}

fn extract_turn(
    turn: &str,
    speaker: Option<&str>,
    records: Vec<Value>,
) -> Vec<OccurrenceAssertion> {
    let system = brain_protocol::schema::parse_schema(brain_metadata::SYSTEM_SCHEMA_SOURCE)
        .expect("parse shipped extractor");
    let schema = system
        .items
        .into_iter()
        .find_map(|item| match item {
            SchemaItem::Extractor(extractor) if extractor.name == "llm_predicate" => {
                extractor.fields.into_iter().find_map(|field| match field {
                    ExtractorField::Schema(schema) => Some(schema),
                    _ => None,
                })
            }
            _ => None,
        })
        .expect("shipped response schema");
    let response = json!({
        "version": 1, "entities": [], "statements": [], "relations": [], "questions": [],
        "records": records
    });
    let extractor = LlmExtractor::build(
        ExtractorId::from(3),
        "brain:llm_predicate".into(),
        ExtractorTarget::EntityOrStatement,
        Arc::new(brain_llm::FixedResolver::new(Arc::new(Response(
            response.to_string(),
        )))),
        "fixture-chat".into(),
        None,
        "{TEXT}".into(),
        None,
        LlmExtractor::compile_schema(Some(&schema)).expect("compile shipped schema"),
        0.0,
        Duration::from_secs(5),
        None,
    );
    let registry = ExtractorRegistry::new();
    let memory = Memory {
        speaker: speaker.map(str::to_owned),
        id: MemoryId::pack(0, 1, 0),
        space: SpaceId::derive_from_string("acme", "occurrences"),
        session_id: SessionId(0),
        kind: MemoryKind::Episodic,
        salience: Salience::default(),
        text: Some(turn.into()),
        created_at_unix_ms: ANCHOR / 1_000_000 + 86_400_000,
        last_accessed_at_unix_ms: 0,
        occurred_at_unix_nanos: Some(ANCHOR),
    };
    let context = ExtractionContext {
        memory_namespaces: None,
        declared_entity_types: None,
        candidate_predicates: None,
        declared_kinds: None,
        entity_type_labels: None,
        llm_cache: None,
        schema_version: 1,
        now_unix_nanos: ANCHOR + 500_000_000_000_000,
        registry: &registry,
        prior_tier_items: None,
        extractor_context: None,
    };
    let result = futures_lite::future::block_on(extractor.run(&context, &memory));
    assert_eq!(
        result.status,
        ExtractionStatus::Success,
        "{}",
        result.status_reason
    );
    result
        .items
        .into_iter()
        .map(|item| match item {
            ExtractedItem::Occurrence { assertion, .. } => *assertion,
            other => panic!("unexpected extraction item: {other:?}"),
        })
        .collect()
}

fn record(id: u16, evidence: &str, kind: &str, roles: &[(&str, &str)]) -> Value {
    json!({
        "local_id": id, "turn": "current", "kind": kind, "predicate": "brain:catalogued",
        "modality": "asserted", "polarity": "affirmed", "reporter": null, "evidence": evidence,
        "roles": roles.iter().map(|(role, quote)| json!({
            "role": role, "turn": "current", "quote": quote
        })).collect::<Vec<_>>(),
        "time": null, "numbers": [], "questions": [], "plan_status": null, "link": null
    })
}

fn time(kind: &str, raw: &str, reference: Option<&str>, start: i64, end: Option<i64>) -> Value {
    json!({
        "kind": kind, "precision": "relative", "raw": raw, "reference_turn": reference,
        "start_unix_nanos": 1, "end_unix_nanos": 2,
        "start_offset_seconds": start, "end_offset_seconds": end
    })
}

#[test]
fn extractor_role_time_attribution() {
    let narrated = "Zoë says Alice catalogued amber in Lyon.";
    let mut report = record(
        0,
        narrated,
        "occurrence",
        &[("actor", "Alice"), ("theme", "amber"), ("place", "Lyon")],
    );
    report["modality"] = json!("reported");
    report["reporter"] = json!("Zoë");
    let mut plan = record(
        1,
        "Alice plans to catalogue jade.",
        "plan",
        &[("actor", "Alice")],
    );
    plan["plan_status"] = json!("intended");
    let mut duration = record(
        2,
        "Alice has catalogued for 5 years.",
        "state",
        &[("actor", "Alice")],
    );
    duration["time"] = time(
        "duration",
        "5 years",
        Some("current"),
        -FIVE_YEARS_SECONDS,
        Some(0),
    );
    let mut elliptical = record(3, "Yesterday, too.", "occurrence", &[]);
    elliptical["time"] = time("point", "Yesterday", Some("current"), -86_400, None);
    let records = extract(vec![report, plan, duration, elliptical]);
    assert_eq!(records.len(), 4);
    assert_eq!(records[0].evidence().text(TURN), Some(narrated));
    assert_eq!(records[0].modality(), OccurrenceModality::Reported);
    assert_eq!(
        records[0].reporter().expect("reporter span").text(TURN),
        Some("Zoë")
    );
    let roles: Vec<_> = records[0]
        .roles()
        .iter()
        .map(|(role, span)| (*role, span.text(TURN)))
        .collect();
    assert_eq!(
        roles,
        [
            (OccurrenceRole::Actor, Some("Alice")),
            (OccurrenceRole::Theme, Some("amber")),
            (OccurrenceRole::Place, Some("Lyon"))
        ]
    );
    assert_eq!(records[1].kind(), OccurrenceKind::Plan);
    assert_eq!(records[1].plan_status(), Some(PlanStatus::Intended));
    assert!(!records[1].is_asserted_occurrence());
    let duration = records[2].time().expect("duration");
    assert_eq!(duration.kind, TemporalKind::Duration);
    assert_eq!(duration.precision, TimePrecision::Relative);
    assert_eq!(duration.raw, "5 years");
    assert_eq!(
        duration.reference_turn,
        Some(MemoryId::pack(0, 1, 0).to_be_bytes())
    );
    assert_eq!(duration.reference_unix_nanos, Some(ANCHOR));
    assert_eq!(
        duration.start_unix_nanos,
        Some(ANCHOR - FIVE_YEARS_SECONDS as u64 * 1_000_000_000)
    );
    assert_eq!(duration.end_unix_nanos, Some(ANCHOR));
    assert_eq!(
        records[3].time().expect("elliptical time").start_unix_nanos,
        Some(ANCHOR - 86_400_000_000_000)
    );
}

#[test]
fn occurrence_invalid_role_span() {
    let records = extract(vec![record(
        0,
        "Alice catalogued amber",
        "occurrence",
        &[("actor", "Alice"), ("place", "Oslo")],
    )]);
    assert_eq!(records.len(), 1);
    let roles = records[0].roles();
    assert_eq!(roles.len(), 1);
    assert_eq!(roles[0].0, OccurrenceRole::Actor);
    assert_eq!(roles[0].1.text(TURN), Some("Alice"));
}

#[test]
fn occurrence_unresolved_time_reference() {
    let mut assertion = record(0, "Yesterday, too.", "occurrence", &[]);
    assertion["time"] = time("point", "Yesterday", None, -86_400, None);
    let records = extract(vec![assertion]);
    assert_eq!(records.len(), 1);
    let time = records[0].time().expect("unresolved time");
    assert_eq!(time.raw, "Yesterday");
    assert_eq!(time.reference_turn, None);
    assert_eq!(time.reference_unix_nanos, None);
    assert_eq!(time.start_unix_nanos, None);
    assert_eq!(time.end_unix_nanos, None);
}

#[test]
fn extraction_binds_turn_speaker_without_replacing_narrated_actor() {
    let turn = "I catalogued amber. Alice catalogued jade.";
    let assertions = extract_turn(
        turn,
        Some("zoë"),
        vec![
            record(0, "I catalogued amber", "occurrence", &[("actor", "I")]),
            record(
                1,
                "Alice catalogued jade",
                "occurrence",
                &[("actor", "Alice")],
            ),
        ],
    );
    let actor = |assertion: &OccurrenceAssertion| {
        brain_metadata::OccurrenceProjection::new(assertion.clone(), turn, |name| match name {
            "zoë" => Some(1),
            "Alice" => Some(2),
            _ => None,
        })
        .bindings()
        .iter()
        .map(|&(role, entity, span)| (role, entity, span.text(turn)))
        .collect::<Vec<_>>()
    };
    assert_eq!(assertions.len(), 2);
    assert_eq!(assertions[0].reporter_name(turn), Some("zoë"));
    assert_eq!(
        actor(&assertions[0]),
        vec![(OccurrenceRole::Actor, 1, Some("I"))]
    );
    assert_eq!(assertions[1].reporter_name(turn), Some("zoë"));
    assert_eq!(
        actor(&assertions[1]),
        vec![(OccurrenceRole::Actor, 2, Some("Alice"))]
    );
}
