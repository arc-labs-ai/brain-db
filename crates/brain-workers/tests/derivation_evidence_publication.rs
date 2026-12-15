use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use brain_core::nodes::assertion::{Modality, Polarity};
use brain_core::nodes::assertion_derivation::{
    AssertionSetRows, ComposeLimits, DerivationAttemptContext, DerivationGeneration, DerivationKey,
    DetectedMatch, DetectedSpans, SchemaViewLimits,
};
use brain_core::nodes::{Assertion, AssertionKind, AssertionTimeBound};
use brain_core::time::{Span, TimePrecision};
use brain_core::{
    ExtractorId, Memory, MemoryId, MemoryKind, NamespaceId, Salience, SessionId, SpaceId,
    SubjectId, TrustTier,
};
use brain_extractors::framework::assertion_stages::{
    ComposeInput, ComposePort, ComposeStageLimits, DetectInput, DetectLimits,
};
use brain_extractors::llm::LlmComposer;
use brain_extractors::{
    ExtractedItem, ExtractionContext, ExtractionStatus, Extractor, ExtractorRegistry, LlmExtractor,
};
use brain_llm::client::{model_id_hash, LlmFuture};
use brain_llm::{FixedResolver, LlmClient, LlmRequest, LlmResponse};
use brain_metadata::entity::{ops::entity_get, types::entity_type_lookup_rtxn};
use brain_metadata::relation::{ops::relation_get, types::relation_type_lookup_by_qname};
use brain_metadata::schema::{
    declared::{ActiveVocabulary, DeclaredSchemaIds, PredicateMatch},
    predicate::predicate_lookup_by_qname,
    store::schema_upload,
};
use brain_metadata::space_schema::{
    ActiveSchemaSnapshot, SchemaSnapshotLimits, SystemSchemaBaseline,
};
use brain_metadata::system_schema::SYSTEM_SCHEMA_SOURCE;
use brain_metadata::tables::{
    entity_mention::InMemoryEntityKeys,
    memory::{memory_scope_index_put, MemoryMetadata, MemorySubject, MEMORIES_TABLE},
    memory_payload::put_text,
};
use brain_metadata::{
    commit_space_derivation, extraction_queue_enqueue, AdmissionInput, DeclScope, DerivationOrigin,
    DerivationSettlement, MetadataDb, RowScope, SpaceDerivation, SpaceDerivationApplied, TypeScope,
};
use brain_protocol::schema::{
    parse_schema, validator::validate_composed, ExtractorTarget, SchemaItem,
};
use brain_storage::{wal::record::Lsn, NamespaceUuid, SpaceIdentity};
use serde_json::{json, Value};
use uuid::Uuid;

const TURN: &str =
    "Zoë reports that Alice catalogued cobalt for Atlas in Paris in 2024 and joined Atlas.";
const QUESTION: &str = "Which affiliation changed?";
const NS: NamespaceId = NamespaceId(7);
const SUBJECT: SubjectId = SubjectId::from_bytes([0x34; 16]);
const AT: u64 = 1_700_000_000_000_000_000;

const OVERLAY: &str = r#"
namespace fixture

define predicate catalogued {
    kind: Event
    subject: Entity<fixture:Person>
    object: Value<text>
    roles: [
        subject: required Entity<fixture:Person>,
        object: required Value<text>,
        project: optional Entity<fixture:Project>,
        place: optional Entity<fixture:Place>
    ]
}
define relation_type assigned_to {
    from: fixture:Person
    to: fixture:Organization
    cardinality: many-to-many
}
define predicate joined {
    kind: Fact
    subject: Entity<fixture:Person>
    object: Entity<fixture:Organization>
    relation: { relation_type: assigned_to from_role: subject to_role: object }
    fact_types: [Relationship]
}
"#;

struct Script {
    reply: String,
    calls: AtomicUsize,
}

impl LlmClient for Script {
    fn complete<'a>(&'a self, request: LlmRequest) -> LlmFuture<'a> {
        assert!(request
            .messages
            .iter()
            .any(|message| message.content.contains(TURN)));
        self.calls.fetch_add(1, Ordering::Relaxed);
        Box::pin(async {
            Ok(LlmResponse {
                truncated: false,
                content: self.reply.clone(),
                tokens_in: 137,
                tokens_out: 89,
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
        model_id_hash(self.model())
    }
}

fn active_vocabulary(db: &MetadataDb, identity: SpaceIdentity) -> Arc<ActiveVocabulary> {
    let system = parse_schema(SYSTEM_SCHEMA_SOURCE).unwrap();
    let overlay = parse_schema(OVERLAY).unwrap();
    let scope = RowScope::new(NS, identity.space());
    let txn = db.write_txn().unwrap();
    schema_upload(
        &txn,
        &validate_composed(&overlay, &system).unwrap(),
        scope.space_id_bytes,
        AT,
    )
    .unwrap();
    txn.commit().unwrap();

    let limits = SchemaSnapshotLimits {
        view: SchemaViewLimits {
            max_entries: 512,
            max_text_bytes: 64 * 1024,
        },
        max_label_groups: 16,
        max_labels: 64,
        max_labels_per_group: 16,
        max_prompt_tokens: 64 * 1024,
        max_canonical_bytes: 64 * 1024,
        max_snapshot_bytes: 128 * 1024,
        max_preparation_bytes: 256 * 1024,
    };
    let baseline = Arc::new(SystemSchemaBaseline::new(&system, limits).unwrap());
    let snapshot =
        ActiveSchemaSnapshot::compose(identity, 1, baseline, Some(&overlay), limits).unwrap();
    let txn = db.read_txn().unwrap();
    let mut entities = BTreeMap::new();
    let mut predicates = BTreeMap::new();
    let mut relations = BTreeMap::new();
    for item in snapshot.declarations() {
        match item {
            SchemaItem::EntityType(decl) => {
                let (_, name) = decl.name.split_once(':').unwrap();
                let id = entity_type_lookup_rtxn(
                    &txn,
                    TypeScope::space(NS.raw(), scope.space_id_bytes),
                    name,
                )
                .unwrap()
                .unwrap()
                .id();
                entities.insert(decl.name.clone(), id);
            }
            SchemaItem::Predicate(decl) => {
                let (namespace, name) = decl.name.split_once(':').unwrap();
                let id = predicate_lookup_by_qname(
                    &txn,
                    DeclScope::space(namespace, scope.space_id_bytes),
                    name,
                )
                .unwrap()
                .unwrap()
                .id;
                predicates.insert(decl.name.clone(), id);
            }
            SchemaItem::RelationType(decl) => {
                let (namespace, name) = decl.name.split_once(':').unwrap();
                let id = relation_type_lookup_by_qname(
                    &txn,
                    DeclScope::space(namespace, scope.space_id_bytes),
                    name,
                )
                .unwrap()
                .unwrap()
                .id;
                relations.insert(decl.name.clone(), id);
            }
            _ => {}
        }
    }
    snapshot
        .compile_vocabulary(
            &DeclaredSchemaIds::new(entities, predicates, relations),
            limits.view,
        )
        .unwrap()
}

fn span(quote: &str) -> Span {
    let start = TURN.find(quote).unwrap();
    Span::new(start as u32, (start + quote.len()) as u32).unwrap()
}

fn literal(quote: &str) -> Value {
    json!({"literal": {"citation": {"span": span(quote)}, "value": "text"}})
}

fn response(
    vocabulary: &ActiveVocabulary,
    findings: &DetectedSpans,
    malformed: bool,
    organized: bool,
) -> Value {
    let finding = |text, label| {
        let span = span(text);
        let row = findings
            .as_slice()
            .iter()
            .find(|row| {
                row.span == span
                    && vocabulary
                        .detection_labels()
                        .groups()
                        .iter()
                        .flat_map(|group| &group.labels)
                        .any(|entry| entry.id == row.label && entry.key.as_ref() == label)
            })
            .unwrap();
        json!({"span_id": row.id.0})
    };
    let predicate = |surface| match vocabulary.resolve_predicate(surface) {
        PredicateMatch::Declared { definition, .. } => definition.id,
        PredicateMatch::Unresolved => panic!("expected active predicate {surface}"),
    };
    let actor = if malformed {
        json!({"unresolved": {"citation": {"span": {"start": TURN.len(), "end": TURN.len() + 3}}}})
    } else {
        finding("Alice", "person")
    };
    let mut candidates = vec![json!({
        "evidence": [{"span": span(TURN)}],
        "reporter": literal("Zoë"),
        "predicate_id": predicate("catalogued"),
        "predicate_surface": {"span": span("catalogued")},
        "fact_type": "event",
        "roles": [
            {"role": 0, "value": actor},
            {"role": 1, "value": literal("cobalt")},
            {"role": 2, "value": finding("Atlas", "project")},
            {"role": 3, "value": finding("Paris", "place")}
        ],
        "quantities": [],
        "polarity": "affirmed",
        "modality": "actual",
        "times": [{"absolute": {
            "value": {"civil": {"year": 2024, "month": 1, "day": 1, "hour": 0, "minute": 0, "second": 0, "nanosecond": 0}},
            "precision": TimePrecision::Year,
            "use_as": "event",
            "quote": finding("2024", "time_expression")
        }}]
    })];
    if organized {
        candidates.push(json!({
            "evidence": [{"span": span("Alice")}, {"span": span("joined Atlas")}],
            "reporter": null,
            "predicate_id": predicate("joined"),
            "predicate_surface": {"span": span("joined")},
            "fact_type": "relationship",
            "roles": [
                {"role": 0, "value": finding("Alice", "person")},
                {"role": 1, "value": finding("Atlas", "organization")}
            ],
            "quantities": [],
            "polarity": "affirmed",
            "modality": "actual",
            "times": []
        }));
    }
    json!({"candidates": candidates})
}

struct Published {
    rows: AssertionSetRows,
    applied: SpaceDerivationApplied,
    entity_names: BTreeMap<brain_core::EntityId, (String, brain_core::EntityTypeId)>,
    relations: Vec<brain_core::Relation>,
}

fn derive(malformed: bool, organized: bool) -> Published {
    let dir = tempfile::tempdir().unwrap();
    let db = MetadataDb::open(dir.path().join("records.redb")).unwrap();
    let identity = SpaceIdentity::new(
        NamespaceUuid::from_bytes([1; 16]),
        SpaceId::derive_from_string("test", "derived"),
        Uuid::from_bytes([2; 16]),
    )
    .unwrap();
    let vocabulary = active_vocabulary(&db, identity);
    let schema = vocabulary.schema();
    let memory_id = MemoryId::pack(NS.raw(), 1, 1);
    let deadline = Instant::now() + Duration::from_secs(60);
    let labels = vocabulary.detection_labels();
    let matches = [
        ("Alice", "person"),
        ("Atlas", "project"),
        ("Atlas", "organization"),
        ("Paris", "place"),
        ("2024", "time_expression"),
    ]
    .into_iter()
    .map(|(text, label)| DetectedMatch {
        label: labels
            .groups()
            .iter()
            .flat_map(|group| &group.labels)
            .find(|entry| entry.key.as_ref() == label)
            .unwrap()
            .id,
        span: span(text),
        score: 0.99,
    })
    .collect();
    let findings = DetectInput {
        text: TURN,
        memory_id,
        schema,
        deadline,
        limits: DetectLimits {
            max_group_windows: 16,
            max_findings: 8,
        },
    }
    .complete(matches)
    .unwrap();
    let script = Arc::new(Script {
        reply: response(&vocabulary, findings.value(), malformed, organized).to_string(),
        calls: AtomicUsize::new(0),
    });
    let resolver = FixedResolver::new(script.clone());
    let composer = LlmComposer::new(&resolver, "fixture", None);
    let input = ComposeInput::new(
        TURN,
        None,
        &findings,
        schema,
        deadline,
        ComposeStageLimits {
            max_document_bytes: 8192,
            candidates: ComposeLimits {
                max_candidates: 4,
                max_roles: 8,
            },
        },
    )
    .unwrap();
    let composed = futures_lite::future::block_on(composer.compose(input)).unwrap();
    assert_eq!(script.calls.load(Ordering::Relaxed), 1);

    let scope = RowScope::new(NS, identity.space());
    let mut keys = InMemoryEntityKeys::new([0x5A; 32]);
    keys.admit_subject(SUBJECT, [0x33; 32]);
    let txn = db.statement_write_txn().unwrap();
    let session = SessionId(1);
    let row = MemoryMetadata::new_active(
        memory_id,
        NS,
        identity.space(),
        session,
        memory_id.slot(),
        memory_id.version(),
        Some(MemorySubject::new(SUBJECT).unwrap()),
        TrustTier::Observed,
        MemoryKind::Episodic,
        [0; 16],
        0.5,
        0,
        AT,
    )
    .with_encoded_at_lsn(1);
    txn.open_table(MEMORIES_TABLE)
        .unwrap()
        .insert(memory_id.to_be_bytes(), row)
        .unwrap();
    memory_scope_index_put(
        &txn,
        scope.namespace_id,
        scope.space_id_bytes,
        memory_id.to_be_bytes(),
    )
    .unwrap();
    put_text(&txn, Some(&keys), scope, memory_id, TURN.as_bytes()).unwrap();
    extraction_queue_enqueue(&txn, memory_id, AT).unwrap();
    let attempt = DerivationAttemptContext::new(
        DerivationKey::new(memory_id, DerivationGeneration::new(1).unwrap()).unwrap(),
        1,
        None,
        Arc::clone(schema),
    )
    .unwrap();
    let input = AdmissionInput::new(
        identity,
        RowScope::new(NS, identity.space()),
        &attempt,
        TURN,
        findings.value(),
        composed.value(),
    )
    .unwrap();
    let prepared =
        SpaceDerivation::prepare_assertions(&txn, &keys, &vocabulary, input, &|_| None).unwrap();
    let rows = prepared.rows().clone();
    let derivation = SpaceDerivation::new(
        identity,
        NS,
        DerivationOrigin::Extraction { memory_id },
        Some(SUBJECT),
        session,
        AT,
        DerivationSettlement::Assertions(prepared),
    )
    .unwrap();
    let applied = commit_space_derivation(txn, &derivation, &keys, Lsn(2)).unwrap();
    let txn = db.read_txn().unwrap();
    let entity_names = applied
        .entities()
        .iter()
        .map(|&id| {
            let entity = entity_get(&txn, &keys, id).unwrap().unwrap();
            (id, (entity.canonical_name.unwrap(), entity.entity_type))
        })
        .collect();
    let relations = applied
        .relations()
        .iter()
        .map(|&id| relation_get(&txn, id).unwrap().unwrap())
        .collect();
    Published {
        rows,
        applied,
        entity_names,
        relations,
    }
}

fn slot_quote(slot: &brain_core::nodes::CitedValue) -> &str {
    let brain_core::nodes::Citation::Span(span) = slot.citation else {
        panic!("expected a cited slot: {slot:?}");
    };
    span.slice(TURN).unwrap()
}

fn event(result: &Published) -> &Assertion {
    result
        .rows
        .assertions()
        .iter()
        .find(|row| row.kind() == AssertionKind::Event)
        .expect("accepted grounded event")
}

#[test]
fn roles_and_entity_identity() {
    let result = derive(false, true);
    let event = event(&result);
    let slots = event
        .roles()
        .iter()
        .map(brain_core::nodes::Role::filler)
        .chain(
            event
                .circumstances()
                .iter()
                .map(brain_core::nodes::Circumstance::filler),
        )
        .collect::<Vec<_>>();
    let brain_core::nodes::Value::Entity { id: actor, .. } = slots[0].value else {
        panic!("named actor must become an entity");
    };
    assert_eq!(result.entity_names[&actor].0, "Alice");
    for (filler, text) in slots.iter().zip(["Alice", "cobalt", "Atlas", "Paris"]) {
        assert_eq!(slot_quote(filler), text);
    }
    assert_eq!(
        event.attribution()[0].span.unwrap().slice(TURN).unwrap(),
        "Zoë"
    );
    let time = event.time().expect("expected a resolved event time");
    assert!(matches!(
        time.resolve(|_| None).start(),
        AssertionTimeBound::Known(_)
    ));
    assert_eq!(time.span().unwrap().slice(TURN).unwrap(), "2024");
    assert_eq!(time.precision(), TimePrecision::Year);
    let atlas_types: std::collections::BTreeSet<_> = result
        .entity_names
        .values()
        .filter_map(|(name, entity_type)| (name == "Atlas").then_some(*entity_type))
        .collect();
    assert_eq!(atlas_types.len(), 2);
    assert_eq!(result.applied.outcome().receipt().counts().dropped, 0);
}

#[test]
fn question_and_relationship_evidence() {
    let baseline = derive(false, false);
    let organized = derive(false, true);
    assert_eq!(
        organized.applied.outcome().receipt().counts().statements,
        baseline.applied.outcome().receipt().counts().statements + 1
    );
    assert!(baseline.relations.is_empty());
    assert_eq!(organized.relations.len(), 1);
    assert!(organized.rows.assertions().len() > baseline.rows.assertions().len());
    let edge = &organized.relations[0];
    assert_eq!(organized.entity_names[&edge.from_entity].0, "Alice");
    assert_eq!(organized.entity_names[&edge.to_entity].0, "Atlas");
    assert_eq!(edge.polarity, Polarity::Affirmed);
    assert_eq!(edge.modality, Modality::Actual);
    assert_grounded_question();
}

#[test]
fn malformed_candidate_keeps_turn() {
    let result = derive(true, true);
    assert_eq!(result.applied.outcome().receipt().counts().dropped, 1);
    assert!(result
        .rows
        .assertions()
        .iter()
        .all(|row| row.kind() != AssertionKind::Event));
    assert_eq!(result.relations.len(), 1);
    assert_grounded_question();
}

fn assert_grounded_question() {
    let script = Arc::new(Script {
        reply: json!({"questions": [{"question": QUESTION, "answer": "catalogued cobalt"}]})
            .to_string(),
        calls: AtomicUsize::new(0),
    });
    let extractor = LlmExtractor::build(
        ExtractorId::from(3),
        "fixture:question".into(),
        ExtractorTarget::EntityOrStatement,
        Arc::new(FixedResolver::new(script.clone())),
        script.model().into(),
        None,
        "Extract a question and its answer from the turn".into(),
        None,
        None,
        0.7,
        Duration::from_secs(60),
        None,
    );
    let registry = ExtractorRegistry::new();
    let context = ExtractionContext {
        memory_namespaces: None,
        declared_entity_types: None,
        candidate_predicates: None,
        declared_kinds: None,
        entity_type_labels: None,
        llm_cache: None,
        schema_version: 1,
        now_unix_nanos: AT,
        registry: &registry,
        prior_tier_items: None,
        extractor_context: None,
    };
    let memory = Memory {
        id: MemoryId::pack(NS.raw(), 1, 1),
        space: SpaceId::derive_from_string("test", "derived"),
        session_id: SessionId(1),
        kind: MemoryKind::Episodic,
        salience: Salience::default(),
        text: Some(TURN.into()),
        ingested_at: brain_core::nodes::IngestedAt::from_commit_clock(0),
        last_accessed_at_unix_ms: 0,
        source_context: None,
    };
    let result = futures_lite::future::block_on(extractor.run(&context, &memory));
    assert_eq!(
        result.status,
        ExtractionStatus::Success,
        "{}",
        result.status_reason
    );
    assert_eq!(script.calls.load(Ordering::Relaxed), 1);
    assert!(result.items.iter().any(|item| matches!(
        item,
        ExtractedItem::AnsweredQuestion { text, answer, .. }
            if text == QUESTION && answer.text(TURN) == Some("catalogued cobalt")
    )));
}
