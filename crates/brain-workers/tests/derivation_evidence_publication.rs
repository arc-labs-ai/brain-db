use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use brain_core::nodes::assertion::{Modality, Polarity};
use brain_core::nodes::assertion_derivation::{
    AssertionSetRows, ComposeLimits, DerivationAttemptContext, DerivationGeneration, DerivationKey,
    DetectedMatch,
};
use brain_core::nodes::{Assertion, AssertionKind, AssertionTimeBound};
use brain_core::time::{Span, TimePrecision};
use brain_core::{
    ExtractorId, Memory, MemoryId, MemoryKind, NamespaceId, RequestId, Salience, SessionId,
    SpaceId, SubjectId, TrustTier,
};
use brain_extractors::framework::assertion_stages::{
    compose_windows, ComposeInput, ComposeStageLimits, ComposeWindowLimits, DetectInput,
    DetectLimits,
};
use brain_extractors::llm::LlmComposer;
use brain_extractors::{
    ExtractedItem, ExtractionContext, ExtractionStatus, Extractor, ExtractorRegistry, LlmExtractor,
};
use brain_llm::client::{model_id_hash, LlmFuture};
use brain_llm::{FixedResolver, LlmClient, LlmRequest, LlmResponse};
use brain_metadata::db::SPACE_RECORDS_OWNER_TABLE;
use brain_metadata::entity::ops::entity_get;
use brain_metadata::namespace::namespace_intern_or_get;
use brain_metadata::relation::ops::relation_get;
use brain_metadata::relation_type_get;
use brain_metadata::schema::declared::ActiveVocabulary;
use brain_metadata::space_schema::{
    commit_space_schema, materialize_space_schema_tables, SchemaSnapshotLimits, SpaceSchemaDecls,
    SpaceSchemaMode, SpaceSchemaOrigin, SpaceSchemaOutcome, SpaceSchemaRequest,
};
use brain_metadata::system_schema::system_declarations;
use brain_metadata::tables::{
    entity_mention::InMemoryEntityKeys,
    memory::{memory_scope_index_put, MemoryMetadata, MemorySubject, MEMORIES_TABLE},
    memory_payload::put_text,
    space::{space_key, SpaceMetadata, SPACES_TABLE},
};
use brain_metadata::{
    commit_space_derivation, extraction_queue_enqueue, AdmissionInput, DerivationOrigin,
    DerivationSettlement, MetadataDb, RowScope, SpaceDerivation, SpaceDerivationApplied,
};
use brain_protocol::schema::{parse_schema, validator::validate_composed, ExtractorTarget};
use brain_storage::{wal::record::Lsn, NamespaceUuid, SpaceIdentity};
use serde_json::{json, Value};
use uuid::Uuid;

const TURN: &str =
    "Zoë reports that Alice catalogued cobalt for Atlas in Paris in 2024 and joined Borealis.";
const QUESTION: &str = "Which affiliation changed?";
const NS: NamespaceId = NamespaceId(7);
const SUBJECT: SubjectId = SubjectId::from_bytes([0x34; 16]);
const AT: u64 = 1_700_000_000_000_000_000;

const OVERLAY: &str = r#"
namespace fixture

define entity_type Person {}
define entity_type Project {}
define entity_type Place {}
define entity_type Organization {}

define label_group evidence_referents {
    kind: Entity
    labels: [
        evidence_person: "named person" -> Person,
        evidence_project: "named project" -> Project,
        evidence_place: "named place" -> Place,
        evidence_organization: "named organization" -> Organization
    ]
}

define predicate catalogued {
    kind: Event
    subject: Entity<fixture:Person>
    object: Value<text>
    roles: [
        subject: required Entity<fixture:Person>,
        object: required text,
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
        let followup = request
            .messages
            .iter()
            .any(|message| message.content.contains("\"target_mentions\""));
        Box::pin(async move {
            Ok(LlmResponse {
                truncated: false,
                content: if followup {
                    r#"{"assertions":[]}"#.into()
                } else {
                    self.reply.clone()
                },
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

fn active_vocabulary(db: &MetadataDb, identity: SpaceIdentity) -> (ActiveVocabulary, NamespaceId) {
    let system = system_declarations().unwrap();
    let txn = db.write_txn().unwrap();
    let namespace = namespace_intern_or_get(&txn, "fixture", AT).unwrap();
    let scope = RowScope::new(namespace, identity.space());
    materialize_space_schema_tables(&txn).unwrap();
    let mut owner = [0; 64];
    owner[..16].copy_from_slice(identity.namespace().as_bytes());
    owner[16..32].copy_from_slice(identity.space().0.as_bytes());
    owner[32..48].copy_from_slice(identity.generation().as_bytes());
    txn.open_table(SPACE_RECORDS_OWNER_TABLE)
        .unwrap()
        .insert("generation", owner.as_slice())
        .unwrap();
    txn.open_table(SPACES_TABLE)
        .unwrap()
        .insert(
            space_key(namespace.raw(), scope.space_id_bytes),
            SpaceMetadata::new(AT, "fixture".into(), None),
        )
        .unwrap();
    let baseline = system.baseline().initial(identity).unwrap();
    txn.open_table(MetadataDb::SPACE_SCHEMA_GENERATION_TABLE)
        .unwrap()
        .insert(
            (),
            (
                baseline.effective_epoch(),
                *baseline.generation_id().as_bytes(),
            ),
        )
        .unwrap();
    txn.commit().unwrap();

    let overlay = parse_schema(OVERLAY).unwrap();
    let overlay = SpaceSchemaDecls::from_schema(
        validate_composed(&overlay, system.schema().as_schema()).unwrap(),
    )
    .unwrap();
    let upload = SpaceSchemaRequest::new(
        SpaceSchemaOrigin {
            identity,
            namespace,
            request_id: RequestId::from([1; 16]),
            request_digest: *blake3::hash(OVERLAY.as_bytes()).as_bytes(),
            at_unix_nanos: AT,
        },
        SpaceSchemaMode::Merge(overlay),
        1,
    )
    .unwrap();
    assert_eq!(
        commit_space_schema(db.statement_write_txn().unwrap(), &upload, Lsn(1)).unwrap(),
        SpaceSchemaOutcome::Applied { version: 1 }
    );
    let vocabulary = ActiveVocabulary::read_exact(
        &db.read_txn().unwrap(),
        scope,
        identity,
        SchemaSnapshotLimits::EMBEDDED,
    )
    .unwrap();
    (vocabulary, namespace)
}

fn span(quote: &str) -> Span {
    let start = TURN.find(quote).unwrap();
    Span::new(start as u32, (start + quote.len()) as u32).unwrap()
}

fn response(malformed: bool, organized: bool) -> Value {
    let actor = if malformed { "missing actor" } else { "Alice" };
    let mut assertions = vec![json!({
        "id": null, "quote": "Zoë reports that Alice catalogued cobalt for Atlas in Paris in 2024",
        "predicate": {"base_form": "catalogued", "definition": "record an item in a catalogue", "symmetric": false},
        "roles": [{"role": "subject", "quote": actor, "description": null}, {"role": "object", "quote": "cobalt", "description": null},
            {"role": "project", "quote": "Atlas", "description": null}],
        "circumstances": [{"kind": "location", "quote": "Paris"}],
        "polarity": "positive", "modality": "actual", "recurrence": "single", "property": null,
        "time": {"value": "2024", "precision": "year", "anchor": null, "quote": "2024", "rule": null},
        "source": {"who": "Zoë", "relayed_by": null}, "basis": "stated", "links": [], "value_time": null,
    })];
    if organized {
        assertions.push(json!({
            "id": null, "quote": "joined Borealis.",
            "predicate": {"base_form": "joined", "definition": "become a member of a group", "symmetric": false},
            "roles": [{"role": "subject", "value": "Alice"}, {"role": "object", "quote": "Borealis", "description": null}],
            "circumstances": [], "polarity": "positive", "modality": "actual", "recurrence": "single", "property": null,
            "time": {"value": null, "precision": "unknown", "anchor": "time unstated", "quote": null, "rule": null},
            "source": {"who": "Zoë", "relayed_by": null}, "basis": "stated", "links": [], "value_time": null,
        }));
    }
    json!({"assertions": assertions})
}

struct Published {
    rows: AssertionSetRows,
    applied: SpaceDerivationApplied,
    entity_names: BTreeMap<brain_core::EntityId, (String, brain_core::EntityTypeId)>,
    relations: Vec<brain_core::Relation>,
    /// The name of each published relation's type.
    relation_types: BTreeMap<brain_core::RelationTypeId, String>,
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
    let (vocabulary, namespace) = active_vocabulary(&db, identity);
    let schema = vocabulary.schema();
    let memory_id = MemoryId::pack(namespace.raw(), 1, 1);
    let deadline = Instant::now() + Duration::from_secs(60);
    let labels = vocabulary.detection_labels();
    let matches = [
        ("Alice", "evidence_person"),
        ("Atlas", "evidence_project"),
        ("Borealis", "evidence_organization"),
        ("Paris", "evidence_place"),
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
        reply: response(malformed, organized).to_string(),
        calls: AtomicUsize::new(0),
    });
    let resolver = FixedResolver::new(script.clone());
    let composer = LlmComposer::new(&resolver, "fixture", None);
    let input = ComposeInput::new(
        TURN,
        brain_extractors::framework::assertion_stages::MemoryOrigin {
            source: None,
            // Recorded 2026-12-16; the turn's 2024 event is before it.
            ingested_at: brain_core::nodes::IngestedAt::from_commit_clock(
                1_797_415_200_000_000_000,
            ),
            known: brain_core::nodes::KnownProperties::none(),
            relations: brain_core::nodes::KnownRelations::none(),
            entities: brain_core::nodes::KnownEntities::none(),
            preceding: brain_core::nodes::PrecedingTurns::none(),
        },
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
    let composed = futures_lite::future::block_on(compose_windows(
        &composer,
        input,
        ComposeWindowLimits::for_prompt(4096, 1),
        Duration::from_secs(60),
        |_| std::future::pending(),
    ))
    .unwrap();
    assert!((1..=2).contains(&script.calls.load(Ordering::Relaxed)));

    let scope = RowScope::new(namespace, identity.space());
    let mut keys = InMemoryEntityKeys::new([0x5A; 32]);
    keys.admit_subject(SUBJECT, [0x33; 32]);
    let txn = db.statement_write_txn().unwrap();
    let session = SessionId(1);
    let row = MemoryMetadata::new_active(
        memory_id,
        namespace,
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
        brain_core::nodes::IngestedAt::from_commit_clock(0),
        Arc::clone(schema),
    )
    .unwrap();
    let input = AdmissionInput::new(
        identity,
        RowScope::new(namespace, identity.space()),
        &attempt,
        TURN,
        findings.value(),
        composed.value(),
    )
    .unwrap();
    let prepared =
        SpaceDerivation::prepare_assertions(&txn, &keys, &vocabulary, input, &|_| None).unwrap();
    let rows = prepared.rows().clone();
    let derivation = {
        let settlement = DerivationSettlement::Assertions(prepared);
        SpaceDerivation::new(
            identity,
            namespace,
            DerivationOrigin::Extraction { memory_id },
            Some(SUBJECT),
            session,
            brain_core::derivation_order::DerivationStamp::new(
                brain_core::derivation_order::OriginKey::new(
                    settlement.source_revision().unwrap_or(1),
                )
                .unwrap(),
                AT,
            )
            .unwrap(),
            settlement,
        )
    }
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
        .collect::<Vec<brain_core::Relation>>();
    let relation_types = relations
        .iter()
        .map(|relation| {
            let relation_type = relation_type_get(&txn, relation.relation_type)
                .unwrap()
                .unwrap();
            (relation.relation_type, relation_type.name)
        })
        .collect();
    Published {
        rows,
        applied,
        entity_names,
        relations,
        relation_types,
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
        .unwrap_or_else(|| panic!("expected a grounded event: {:?}", result.rows.receipt()))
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
    for text in ["Alice", "cobalt", "Atlas", "Paris"] {
        assert!(slots.iter().any(|filler| slot_quote(filler) == text));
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
    // Each labelled name is one entity of its own declared type.
    let types_of = |spelling: &str| {
        result
            .entity_names
            .values()
            .filter_map(|(name, entity_type)| (name == spelling).then_some(*entity_type))
            .collect::<std::collections::BTreeSet<_>>()
    };
    assert_eq!(types_of("Atlas").len(), 1);
    assert_eq!(types_of("Borealis").len(), 1);
    assert_ne!(types_of("Atlas"), types_of("Borealis"));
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
    // The declared relation is the one of the schema's `assigned_to` type;
    // every other relation is a projected link filed under its predicate's
    // own type.
    let declared = |published: &Published| {
        published
            .relations
            .iter()
            .filter(|relation| published.relation_types[&relation.relation_type] == "assigned_to")
            .cloned()
            .collect::<Vec<_>>()
    };
    assert!(declared(&baseline).is_empty());
    let organized_declared = declared(&organized);
    assert_eq!(organized_declared.len(), 1);
    assert!(organized.rows.assertions().len() > baseline.rows.assertions().len());
    let edge = &organized_declared[0];
    assert_eq!(organized.entity_names[&edge.from_entity].0, "Alice");
    assert_eq!(organized.entity_names[&edge.to_entity].0, "Borealis");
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
