#![cfg(target_os = "linux")]

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use brain_core::nodes::assertion::{Modality, Polarity};
use brain_core::nodes::assertion_derivation::{
    AdmissionDiagnosticKind, AdmissionDisposition, AdmissionReason, AdmitReceiptRow,
    AssertionCandidate, AssertionCandidateParts, AssertionSchema, AssertionSetRows,
    CandidateEntity, CandidateEntityRef, CandidateOutcome, CandidatePredicate, CandidateRef,
    CandidateRole, CandidateSlot, CitationRef, ComposeDisposition, ComposeLimits, ComposeReason,
    ComposeReceiptRow, ComposeRefusal, ComposedAssertions, ComposedCandidate,
    DerivationAttemptContext, DerivationGeneration, DerivationKey, DetectFailure, DetectedMatch,
    DetectedSpans, DowngradeReason, FactFieldPath, ProposedTime, ProposedTimeUse, SlotDowngrade,
    SpanId, StageState,
};
use brain_core::nodes::{
    AnchorOffset, AnchorRelation, AssertionKind, AssertionPredicate, AssertionTime,
    AssertionTimeBound, AssertionTimeBounds, Citation, Modality as AssertionModality,
    Polarity as AssertionPolarity, PredicateResolution, Recurrence, StructuralSlot,
    Value as AssertionValue, Zone,
};
use brain_core::time::{CivilDateTime, Span, TimePoint, TimePrecision};
use brain_core::{
    MemoryId, MemoryKind, PredicateId, RelationId, RequestId, SessionId, SpaceId, SubjectId,
    TrustTier,
};
use brain_extractors::classifier::model::{
    ClassifiedSpan, ClassifyBudget, ClassifyProgress, GroupedClassifyRequest,
};
use brain_extractors::classifier::offload::{
    ClassifiedBatchFuture, ClassifiedOutcomeFuture, GroupedClassifiedFuture,
};
use brain_extractors::classifier::{
    ClassifierDetectionConfig, ClassifierExtractor, ClassifierModel, ClassifierOffload,
};
use brain_extractors::framework::assertion_stages::{
    compose_windows, ComposeInput, ComposeStageLimits, ComposeWindowLimits, DetectInput,
    DetectLimits, DetectPort,
};
use brain_extractors::llm::LlmComposer;
use brain_extractors::ExtractorError;
use brain_llm::{client::LlmFuture, FixedResolver, LlmClient, LlmRequest, LlmResponse};
use brain_metadata::db::SPACE_RECORDS_OWNER_TABLE;
use brain_metadata::namespace::namespace_intern_or_get;
use brain_metadata::relation::ops::{relation_get, relations_with_evidence};
use brain_metadata::schema::declared::ActiveVocabulary;
use brain_metadata::space_schema::{
    commit_space_schema, materialize_space_schema_tables, SchemaSnapshotLimits, SpaceSchemaDecls,
    SpaceSchemaMode, SpaceSchemaOrigin, SpaceSchemaOutcome, SpaceSchemaRequest,
};
use brain_metadata::system_schema::system_declarations;
use brain_metadata::tables::entity_mention::InMemoryEntityKeys;
use brain_metadata::tables::memory::{
    memory_scope_index_put, MemoryMetadata, MemorySubject, MEMORIES_TABLE,
};
use brain_metadata::tables::memory_payload::{open_text_in_write, put_text};
use brain_metadata::tables::space::{space_key, SpaceMetadata, SPACES_TABLE};
use brain_metadata::{
    apply_space_derivation_in_txn, commit_space_derivation, extraction_queue_enqueue,
    relation_type_get, AdmissionInput, DerivationOrigin, DerivationSettlement, MetadataDb,
    OwnerRefusal, PreparedAssertionSet, RowScope, SpaceAssertionTable, SpaceDerivation,
    SpaceDerivationError, SpaceDerivationOutcome,
};
use brain_protocol::schema::{parse_schema, validator::validate_composed};
use brain_storage::{wal::Lsn, NamespaceUuid, SpaceIdentity};
use futures_lite::future::block_on;
use serde_json::{json, Value};

const OVERLAY: &str = r#"
namespace fixture
define entity_type Supplier {}
define entity_type Component {}
define label_group supply_referents {
    kind: Entity
    labels: [supplier_ref: "supplier reference" -> Supplier,
             component_ref: "component reference" -> Component]
}
define label_group supply_dates {
    kind: TimeExpression
    labels: [supply_date: "supply date expression"]
}
define relation_type supply_link {
    from: Supplier
    to: Component
    cardinality: many-to-many
}
define predicate supplies {
    kind: Relation
    subject: Entity<Supplier>
    object: Entity<Component>
    relation: { relation_type: supply_link from_role: subject to_role: object }
    fact_types: [Relationship]
    aliases: ["provides"]
    description: "Supply from a supplier to a component."
}
"#;

const TURN: &str = "Lúna supplies R7 on 2040-03-10.";
const PREDICATE: &str = "fixture:supplies";
const REFERENTS: &str = "fixture:supply_referents";
const DATES: &str = "fixture:supply_dates";
const SUBJECT: SubjectId = SubjectId::from_bytes([0x22; 16]);
const SESSION: SessionId = SessionId(4);
const RECORDED_AT: u64 = 1_700_000_000_000_000_000;
const SOURCE_REVISION: u64 = 2;
const COMPOSE_LIMITS: ComposeLimits = ComposeLimits {
    max_candidates: 12,
    max_roles: 32,
};

fn quote(text: &str) -> Span {
    quote_in(TURN, text)
}

fn quote_in(source: &str, text: &str) -> Span {
    let start = source.find(text).unwrap();
    Span::new(
        start.try_into().unwrap(),
        (start + text.len()).try_into().unwrap(),
    )
    .unwrap()
}

fn invalid_utf8_span() -> Span {
    Span::new(2, 3).unwrap()
}

fn deadline() -> Instant {
    Instant::now() + Duration::from_secs(30)
}

struct OwnerFixture {
    _dir: tempfile::TempDir,
    db: MetadataDb,
    identity: SpaceIdentity,
    scope: RowScope,
    vocabulary: ActiveVocabulary,
    keys: InMemoryEntityKeys,
    memory: MemoryId,
}

impl OwnerFixture {
    fn with_uploaded_schema() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("records.redb")).unwrap();
        let identity = SpaceIdentity::new(
            NamespaceUuid::allocate(),
            SpaceId::new(),
            uuid::Uuid::now_v7(),
        )
        .unwrap();
        let system = system_declarations().unwrap();
        let baseline = system.baseline().initial(identity).unwrap();
        let txn = db.write_txn().unwrap();
        let namespace = namespace_intern_or_get(&txn, "fixture", RECORDED_AT).unwrap();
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
                space_key(scope.namespace_id, scope.space_id_bytes),
                SpaceMetadata::new(RECORDED_AT, "fixture".into(), None),
            )
            .unwrap();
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
                at_unix_nanos: RECORDED_AT,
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
        let mut keys = InMemoryEntityKeys::new([0x5a; 32]);
        keys.admit_subject(SUBJECT, [0x33; 32]);
        Self {
            _dir: dir,
            db,
            identity,
            scope,
            vocabulary,
            keys,
            memory: MemoryId::pack(namespace.raw(), 1, 1),
        }
    }

    fn schema(&self) -> &AssertionSchema {
        self.vocabulary.schema()
    }

    fn predicate(&self) -> PredicateId {
        self.schema()
            .predicates()
            .iter()
            .find(|predicate| predicate.key.as_ref() == PREDICATE)
            .unwrap()
            .id
    }

    fn seed_source(&self) {
        self.seed_source_text(TURN);
    }

    fn seed_source_text(&self, text: &str) {
        let txn = self.db.write_txn().unwrap();
        let row = MemoryMetadata::new_active(
            self.memory,
            self.scope.namespace(),
            self.identity.space(),
            SESSION,
            self.memory.slot(),
            self.memory.version(),
            Some(MemorySubject::new(SUBJECT).unwrap()),
            TrustTier::Observed,
            MemoryKind::Episodic,
            [0; 16],
            0.5,
            0,
            RECORDED_AT,
        )
        .with_encoded_at_lsn(SOURCE_REVISION);
        txn.open_table(MEMORIES_TABLE)
            .unwrap()
            .insert(self.memory.to_be_bytes(), row)
            .unwrap();
        memory_scope_index_put(
            &txn,
            self.scope.namespace_id,
            self.scope.space_id_bytes,
            self.memory.to_be_bytes(),
        )
        .unwrap();
        put_text(
            &txn,
            Some(&self.keys),
            self.scope,
            self.memory,
            text.as_bytes(),
        )
        .unwrap();
        extraction_queue_enqueue(&txn, self.memory, RECORDED_AT).unwrap();
        txn.commit().unwrap();
    }

    fn detect_input(&self) -> DetectInput<'_> {
        DetectInput {
            memory_id: self.memory,
            text: TURN,
            schema: self.schema(),
            deadline: deadline(),
            limits: DetectLimits {
                max_group_windows: self.schema().detection_labels().groups().len(),
                max_findings: 8,
            },
        }
    }

    fn matches(&self) -> Vec<DetectedMatch> {
        let entities = self.group(REFERENTS);
        let date = &self.group(DATES).labels[0];
        [
            (entities.labels[0].id, "Lúna"),
            (entities.labels[1].id, "R7"),
            (date.id, "2040-03-10"),
        ]
        .into_iter()
        .map(|(label, text)| DetectedMatch {
            label,
            span: quote(text),
            score: 0.9,
        })
        .collect()
    }

    fn group(&self, key: &str) -> &brain_core::nodes::assertion_derivation::DetectionLabelGroup {
        self.schema()
            .detection_labels()
            .groups()
            .iter()
            .find(|group| group.key.as_ref() == key)
            .unwrap()
    }

    fn prepare(
        &self,
        generation: u64,
        revision: u64,
        text: &str,
        findings: &DetectedSpans,
        composed: &ComposedAssertions,
    ) -> Result<PreparedAssertionSet, SpaceDerivationError> {
        let attempt = DerivationAttemptContext::new(
            DerivationKey::new(self.memory, DerivationGeneration::new(generation).unwrap())
                .unwrap(),
            revision,
            None,
            brain_core::nodes::IngestedAt::from_commit_clock(0),
            Arc::clone(self.vocabulary.schema()),
        )
        .unwrap();
        let input = AdmissionInput::new(
            self.identity,
            self.scope,
            &attempt,
            text,
            findings,
            composed,
        )
        .unwrap();
        let txn = self.db.statement_write_txn().unwrap();
        SpaceDerivation::prepare_assertions(&txn, &self.keys, &self.vocabulary, input, &|_| None)
    }

    fn derivation(&self, set: PreparedAssertionSet) -> SpaceDerivation {
        {
            let settlement = DerivationSettlement::Assertions(set);
            SpaceDerivation::new(
                self.identity,
                self.scope.namespace(),
                DerivationOrigin::Extraction {
                    memory_id: self.memory,
                },
                Some(SUBJECT),
                SESSION,
                brain_core::derivation_order::DerivationStamp::new(
                    brain_core::derivation_order::OriginKey::new(
                        settlement.source_revision().unwrap_or(1),
                    )
                    .unwrap(),
                    RECORDED_AT,
                )
                .unwrap(),
                settlement,
            )
        }
        .unwrap()
    }

    fn snapshot(
        &self,
        txn: &redb::ReadTransaction,
    ) -> (Option<(Lsn, AssertionSetRows)>, Vec<RelationId>) {
        (
            SpaceAssertionTable::for_generation(self.identity, self.scope.namespace(), &self.keys)
                .read(txn, self.memory, Some(SUBJECT), TURN)
                .unwrap(),
            relations_with_evidence(txn, self.scope, self.memory).unwrap(),
        )
    }
}

#[derive(Default)]
struct ClassifierScript {
    outputs: Vec<(String, Vec<ClassifiedSpan>)>,
    calls: Mutex<Vec<Vec<String>>>,
}

impl ClassifierModel for ClassifierScript {
    fn predict(&self, text: &str, labels: &[&str]) -> Result<Vec<ClassifiedSpan>, ExtractorError> {
        assert_eq!(text, TURN);
        self.calls
            .lock()
            .unwrap()
            .push(labels.iter().map(|label| (*label).to_owned()).collect());
        Ok(self
            .outputs
            .iter()
            .filter(|(prompt, _)| labels.contains(&prompt.as_str()))
            .flat_map(|(_, findings)| findings.iter().cloned())
            .collect())
    }

    fn version(&self) -> &str {
        "scripted-classifier"
    }
}

enum DispatchScript {
    Run,
    QueueFull,
}

impl ClassifierOffload for DispatchScript {
    fn predict_grouped(
        &self,
        model: Arc<dyn ClassifierModel>,
        mut request: GroupedClassifyRequest,
        cancel: Arc<AtomicBool>,
    ) -> GroupedClassifiedFuture {
        if matches!(self, Self::QueueFull) {
            return Box::pin(std::future::ready(Err(
                ExtractorError::ClassifierUnavailable {
                    code: "overloaded",
                    reason: "bounded queue is full".into(),
                },
            )));
        }
        let budget = ClassifyBudget::new(request.deadline(), cancel);
        Box::pin(async move { model.predict_grouped(&mut request, &budget) })
    }

    fn predict_batch(
        &self,
        _: Arc<dyn ClassifierModel>,
        _: Vec<String>,
        _: Vec<String>,
    ) -> ClassifiedBatchFuture {
        panic!("expected grouped detection")
    }

    fn predict_batch_resumable_within(
        &self,
        _: Arc<dyn ClassifierModel>,
        _: Vec<String>,
        _: Vec<String>,
        _: Vec<Option<ClassifyProgress>>,
        _: ClassifyBudget,
    ) -> ClassifiedOutcomeFuture {
        panic!("expected grouped detection")
    }
}

fn model_span(label: &str, span: Span, confidence: f32) -> ClassifiedSpan {
    ClassifiedSpan {
        label: label.to_owned(),
        text: span.slice(TURN).unwrap_or_default().to_owned(),
        char_start: span.start() as usize,
        char_end: span.end() as usize,
        confidence,
    }
}

fn classifier(model: Arc<ClassifierScript>, offload: DispatchScript) -> ClassifierExtractor {
    ClassifierExtractor::new(
        model,
        Arc::new(offload),
        ClassifierDetectionConfig::default(),
    )
}

/// Uploaded groups each run once. A span scored both as a declared referent
/// and as a date expression is a date: the referent finding is not kept.
#[test]
fn detect_runs_uploaded_prompt_groups_and_a_date_span_is_never_a_referent() {
    let owner = OwnerFixture::with_uploaded_schema();
    let model = Arc::new(ClassifierScript {
        outputs: vec![
            (
                "supplier reference".into(),
                vec![
                    model_span("supplier reference", quote("Lúna"), 0.8),
                    model_span("supplier reference", quote("Lúna"), 0.95),
                ],
            ),
            (
                "supply date expression".into(),
                vec![model_span("supply date expression", quote("Lúna"), 0.9)],
            ),
        ],
        ..ClassifierScript::default()
    });
    let detector = classifier(model.clone(), DispatchScript::Run);
    let result = block_on(detector.detect(owner.detect_input())).unwrap();
    assert_eq!(
        result.schema_generation_id(),
        owner.schema().schema_generation_id()
    );
    let calls = model.calls.lock().unwrap();
    let expected: Vec<Vec<&str>> = owner
        .schema()
        .detection_labels()
        .groups()
        .iter()
        .map(|group| {
            group
                .labels
                .iter()
                .map(|label| label.prompt.as_ref())
                .collect()
        })
        .collect();
    assert_eq!(*calls, expected);
    assert!(calls
        .iter()
        .any(|prompts| prompts == &["supplier reference", "component reference"]));

    let date = owner.group(DATES).labels[0].id;
    let actual: Vec<_> = result
        .value()
        .as_slice()
        .iter()
        .map(|finding| {
            (
                finding.id,
                finding.label,
                finding.span.slice(TURN).unwrap(),
                finding.score,
            )
        })
        .collect();
    assert_eq!(actual, [(SpanId(0), date, "Lúna", 0.9)]);
}

#[test]
fn a_composed_open_kind_types_a_generic_detection_and_yields_to_a_user_typed_detection() {
    let owner = OwnerFixture::with_uploaded_schema();
    owner.seed_source();
    let generic = owner
        .group("brain:referents")
        .labels
        .iter()
        .find(|label| label.key.as_ref() == "thing")
        .unwrap();
    let typed = owner.group(REFERENTS).labels[0].id;
    let default_findings = [DetectedMatch {
        label: generic.id,
        span: quote("Lúna"),
        score: 0.9,
    }];

    for (generation, typed_detection) in [(1, false), (2, true)] {
        let mut matches = default_findings.to_vec();
        if typed_detection {
            matches.push(DetectedMatch {
                label: typed,
                span: quote("Lúna"),
                score: 0.9,
            });
        }
        let findings = owner.detect_input().complete(matches).unwrap();
        let mut candidate = wire_fact(TURN);
        // A detection label is never a kind: the composer names Lúna with
        // the system `thing` kind, which only a user-typed detection outranks.
        candidate["roles"] = json!([{
            "role": "subject", "quote": "Lúna", "description": null,
            "name": "Lúna", "kind": "thing"
        }]);
        let composed = compose_fixture(&owner, &findings, vec![candidate]);
        let set = owner
            .prepare(
                generation,
                SOURCE_REVISION,
                TURN,
                findings.value(),
                composed.value(),
            )
            .unwrap();
        let derivation = owner.derivation(set);
        let applied = commit_space_derivation(
            owner.db.statement_write_txn().unwrap(),
            &derivation,
            &owner.keys,
            Lsn(2 + generation),
        )
        .unwrap();
        // Lúna alone: R7, which no admitted fact cites, is no entity.
        assert_eq!(applied.entities().len(), 1);
        let after = owner.db.read_txn().unwrap();
        let (rows, _) = owner.snapshot(&after);
        let (_, rows) = rows.unwrap();
        let AssertionValue::Entity { id, open_type, .. } =
            &rows.assertions()[0].roles()[0].filler().value
        else {
            panic!("the span must resolve to an entity");
        };
        assert_eq!(
            open_type.as_deref().map(|kind| kind.base_form()),
            (!typed_detection).then_some("thing")
        );
        if !typed_detection {
            let resolved = brain_metadata::entity::ops::entity_resolve_canonical_all_types(
                &after,
                &owner.keys,
                owner.scope,
                "Lúna",
            )
            .unwrap();
            assert_eq!(resolved, [*id]);
        }
        drop(after);
        let txn = owner.db.write_txn().unwrap();
        extraction_queue_enqueue(&txn, owner.memory, RECORDED_AT).unwrap();
        txn.commit().unwrap();
    }
}

#[test]
fn detect_rejects_undeclared_labels_and_bad_source_offsets() {
    let owner = OwnerFixture::with_uploaded_schema();
    for finding in [
        model_span("undeclared output", quote("Lúna"), 0.95),
        model_span("supply date expression", quote("Lúna"), 0.95),
        model_span("supplier reference", invalid_utf8_span(), 0.95),
        model_span(
            "supplier reference",
            Span::new(0, TURN.len() as u32 + 1).unwrap(),
            0.95,
        ),
    ] {
        let detector = classifier(
            Arc::new(ClassifierScript {
                outputs: vec![("supplier reference".into(), vec![finding])],
                ..ClassifierScript::default()
            }),
            DispatchScript::Run,
        );
        assert_eq!(
            block_on(detector.detect(owner.detect_input())),
            Err(DetectFailure::InvalidOutput)
        );
    }
}

#[test]
fn detect_distinguishes_a_miss_from_backpressure_limits_and_deadline() {
    let owner = OwnerFixture::with_uploaded_schema();
    let model = Arc::new(ClassifierScript::default());
    let detector = classifier(model.clone(), DispatchScript::Run);
    let mut input = owner.detect_input();
    input.deadline = Instant::now();
    assert_eq!(
        block_on(detector.detect(input)),
        Err(DetectFailure::Deadline)
    );

    let mut input = owner.detect_input();
    input.limits.max_group_windows -= 1;
    assert_eq!(
        block_on(detector.detect(input)),
        Err(DetectFailure::LimitExceeded)
    );

    let occupied = classifier(model.clone(), DispatchScript::QueueFull);
    assert_eq!(
        block_on(occupied.detect(owner.detect_input())),
        Err(DetectFailure::Deferred)
    );
    assert!(model.calls.lock().unwrap().is_empty());

    assert!(block_on(detector.detect(owner.detect_input()))
        .unwrap()
        .value()
        .as_slice()
        .is_empty());
    assert_eq!(
        model.calls.lock().unwrap().len(),
        owner.detect_input().limits.max_group_windows
    );
}

struct ProviderScript {
    response: Value,
    calls: AtomicUsize,
}

impl LlmClient for ProviderScript {
    fn complete(&self, request: LlmRequest) -> LlmFuture<'_> {
        Box::pin(async move {
            self.calls.fetch_add(1, Ordering::Relaxed);
            let [memory, task] = request.messages.as_slice() else {
                panic!("expected memory then task");
            };
            assert_eq!(memory.role, brain_llm::LlmRole::CachedUserContext);
            let memory: Value = serde_json::from_str(&memory.content).unwrap();
            let task: Value = serde_json::from_str(&task.content).unwrap();
            assert_eq!(memory["text"], TURN);
            assert!(task["instruction"].is_string());
            assert!(memory["sentences"].is_array());
            assert!(request.system_blocks[0]
                .text
                .contains("17. Emit only propositions"));
            let schema = request.response_schema.as_ref().unwrap();
            assert_eq!(
                schema["$defs"]["assertion"]["properties"]["quote"]["type"],
                "string"
            );
            Ok(fixture_response(self.response.to_string()))
        })
    }

    fn model(&self) -> &str {
        "scripted-provider"
    }

    fn model_id_hash(&self) -> u64 {
        brain_llm::client::model_id_hash(self.model())
    }
}

fn fixture_response(content: String) -> LlmResponse {
    LlmResponse {
        content,
        truncated: false,
        tokens_in: 1,
        tokens_out: 1,
        cache_creation_input_tokens: 0,
        cache_read_input_tokens: 0,
        cost_micro_usd: 0,
        model_version: "fixture".into(),
    }
}

fn wire_fact(quote: &str) -> Value {
    json!({
        "id": null, "quote": quote,
        "predicate": {"base_form": "supplies", "definition": "Supply from a supplier to a component.", "symmetric": false},
        "roles": [], "circumstances": [], "polarity": "positive", "modality": "actual",
        "recurrence": "single", "property": null, "basis": "stated", "links": [], "value_time": null,
        "time": {"value": null, "precision": "unknown", "anchor": "time unstated", "quote": null, "rule": null},
        "source": {"who": "unknown creator", "relayed_by": null},
    })
}

fn compose_fixture(
    owner: &OwnerFixture,
    findings: &brain_extractors::framework::assertion_stages::StageOutput<DetectedSpans>,
    candidates: Vec<Value>,
) -> brain_extractors::framework::assertion_stages::StageOutput<ComposedAssertions> {
    let input = ComposeInput::new(
        TURN,
        brain_extractors::framework::assertion_stages::MemoryOrigin {
            source: None,
            ingested_at: brain_core::nodes::IngestedAt::from_commit_clock(0),
            known: brain_core::nodes::KnownProperties::none(),
            relations: brain_core::nodes::KnownRelations::none(),
            entities: brain_core::nodes::KnownEntities::none(),
            preceding: brain_core::nodes::PrecedingTurns::none(),
        },
        findings,
        owner.schema(),
        deadline(),
        ComposeStageLimits {
            max_document_bytes: 8192,
            candidates: COMPOSE_LIMITS,
        },
    )
    .unwrap();
    let scripted = Arc::new(ProviderScript {
        response: json!({"assertions": candidates}),
        calls: AtomicUsize::new(0),
    });
    let resolver = FixedResolver::new(scripted.clone());
    let output = block_on(compose_windows(
        &LlmComposer::new(&resolver, "fixture", None),
        input,
        ComposeWindowLimits::for_prompt(4096, 1),
        Duration::from_secs(5),
        |_| std::future::pending(),
    ))
    .unwrap();
    assert_eq!(
        output.schema_generation_id(),
        owner.schema().schema_generation_id()
    );
    output
}

#[test]
fn quote_compose_grounds_ordered_roles_and_degrades_an_invalid_time() {
    let owner = OwnerFixture::with_uploaded_schema();
    owner.seed_source();
    let findings = owner.detect_input().complete(owner.matches()).unwrap();
    let mut relation = wire_fact(TURN);
    relation["roles"] = json!([{"role": "subject", "quote": "Lúna", "description": null}, {"role": "object", "quote": "R7", "description": null}]);
    relation["time"] = json!({"value": "2040-03-10", "precision": "day", "anchor": null, "quote": "2040-03-10", "rule": null});
    // A supply dated after the memory's reference time is scheduled, not actual.
    relation["modality"] = json!("scheduled");
    let mut malformed = relation.clone();
    malformed["time"]["value"] = json!("2040-02-30");
    malformed["time"] = json!(malformed["time"].to_string());
    let output = compose_fixture(&owner, &findings, vec![relation, malformed]);
    let receipt = output.value().receipt_rows(findings.value()).unwrap();
    assert_eq!(
        receipt.outcomes(),
        &[
            ComposeReceiptRow {
                ordinal: 1,
                outcome: ComposeDisposition::Decoded
            },
            ComposeReceiptRow {
                ordinal: 2,
                outcome: ComposeDisposition::Decoded
            },
        ]
    );
    assert!(output.value().diagnostics().iter().any(|row| {
        row.ordinal == 2
            && row.kind == AdmissionDiagnosticKind::TimeInvalidEdtf
            && row.path.unwrap().to_string() == "facts[1].time.value"
    }));
    let CandidateOutcome::Decoded(degraded) = &output.value().as_slice()[1].outcome else {
        panic!("a fact with an invalid time keeps its roles")
    };
    assert_eq!(degraded.parts().roles.len(), 2);
    let CandidateOutcome::Decoded(candidate) = &output.value().as_slice()[0].outcome else {
        panic!()
    };
    assert_eq!(
        candidate
            .parts()
            .roles
            .iter()
            .map(|role| role.slot())
            .collect::<Vec<_>>(),
        [StructuralSlot::Subject, StructuralSlot::Object]
    );
    assert!(candidate
        .parts()
        .roles
        .iter()
        .all(|role| matches!(role.value(), CandidateSlot::Entity(_))));
    assert_eq!(
        candidate
            .parts()
            .span
            .verify(findings.value(), TURN)
            .unwrap()
            .text(),
        TURN
    );
    let prepared = owner
        .prepare(1, SOURCE_REVISION, TURN, findings.value(), output.value())
        .unwrap();
    let StageState::Completed(admit) = prepared.rows().receipt().admit() else {
        panic!("expected admission outcomes");
    };
    assert!(admit.diagnostics().iter().any(|row| {
        row.ordinal == 2
            && row.kind == AdmissionDiagnosticKind::StringifiedFieldRepaired
            && row.path.unwrap().to_string() == "facts[1].time"
    }));
}

#[test]
fn bad_role_quotes_keep_a_valid_fact_and_refuse_one_that_loses_a_required_role() {
    let owner = OwnerFixture::with_uploaded_schema();
    owner.seed_source();
    let findings = owner.detect_input().complete(owner.matches()).unwrap();
    let mut kept = wire_fact(TURN);
    kept["roles"] = json!([
        {"role": "subject", "quote": "Lúna", "description": null},
        {"role": "object", "quote": "R7", "description": null},
        {"role": "manner", "quote": "0", "description": null},
        {"role": "origin", "quote": "absent", "description": null}
    ]);
    let mut refused = kept.clone();
    refused["roles"][1]["quote"] = json!("0");
    let output = compose_fixture(&owner, &findings, vec![kept, refused]);
    let prepared = owner
        .prepare(1, SOURCE_REVISION, TURN, findings.value(), output.value())
        .unwrap();
    assert_eq!(prepared.rows().assertions().len(), 1);
    assert_eq!(prepared.rows().assertions()[0].roles().len(), 2);
    let StageState::Completed(admit) = prepared.rows().receipt().admit() else {
        panic!("expected admission outcomes");
    };
    assert!(matches!(
        admit.outcomes()[1].disposition,
        AdmissionDisposition::Dropped(AdmissionReason::ComposeRejected(
            ComposeReason::QuoteAmbiguous
        ))
    ));
    for (kind, path) in [
        (
            AdmissionDiagnosticKind::SlotQuoteAmbiguous,
            "facts[0].roles[2].quote",
        ),
        (
            AdmissionDiagnosticKind::SlotQuoteNotFound,
            "facts[0].roles[3].quote",
        ),
    ] {
        assert!(admit.diagnostics().iter().any(|row| {
            row.ordinal == 1 && row.kind == kind && row.path == Some(path.parse().unwrap())
        }));
    }
}

const RESOLVED_SUPPLIER: &str = "Alúna Trading";

fn publish_supplier_alias(
    owner: &OwnerFixture,
    alias: &str,
    generation: u64,
) -> brain_core::EntityId {
    let findings = owner.detect_input().complete(owner.matches()).unwrap();
    let mut fact = wire_fact(TURN);
    fact["roles"] = json!([
        {"role": "subject", "quote": "Lúna", "description": null},
        {"role": "subject", "value": alias},
        {"role": "object", "quote": "R7", "description": null}
    ]);
    let output = compose_fixture(owner, &findings, vec![fact]);
    let set = owner
        .prepare(
            generation,
            SOURCE_REVISION,
            TURN,
            findings.value(),
            output.value(),
        )
        .unwrap();
    let assertion = &set.rows().assertions()[0];
    let brain_core::nodes::Role::Subject(subject) = &assertion.roles()[0] else {
        panic!("expected a subject role");
    };
    let AssertionValue::Entity { id, .. } = &subject.value else {
        panic!("expected a grounded subject");
    };
    let id = *id;
    commit_space_derivation(
        owner.db.statement_write_txn().unwrap(),
        &owner.derivation(set),
        &owner.keys,
        Lsn(generation + 2),
    )
    .unwrap();
    id
}

#[test]
fn resolved_alternate_spelling_is_stored_with_its_cited_memory_and_span() {
    use brain_metadata::entity::ops::{entity_get, entity_mentions};
    use brain_metadata::tables::entity_mention::{
        citations_for_mention_bounds, MentionPayload, SubjectDataKeys,
        ENTITY_MENTION_CITATIONS_TABLE,
    };
    use redb::ReadableTable;

    let owner = OwnerFixture::with_uploaded_schema();
    owner.seed_source();
    let id = publish_supplier_alias(&owner, RESOLVED_SUPPLIER, 1);
    let txn = owner.db.read_txn().unwrap();
    let entity = entity_get(&txn, &owner.keys, id).unwrap().unwrap();
    assert_eq!(entity.canonical_name.as_deref(), Some("Lúna"));
    assert_eq!(entity.aliases, [RESOLVED_SUPPLIER]);
    let stable = entity_mentions(&txn, id)
        .unwrap()
        .into_iter()
        .find(|row| {
            let bytes = owner
                .keys
                .open_mention(row.subject(), &row.aad(), row.sealed())
                .unwrap();
            MentionPayload::decode(&bytes).unwrap().spelling() == RESOLVED_SUPPLIER
        })
        .unwrap();
    let citations = txn.open_table(ENTITY_MENTION_CITATIONS_TABLE).unwrap();
    let (lo, hi) = citations_for_mention_bounds(stable.key());
    let (citation, count) = {
        let mut rows = citations.range(lo..=hi).unwrap();
        (rows.next().unwrap().unwrap().1.value(), rows.count())
    };
    assert_eq!(count, 0);
    assert_eq!(citation.memory_id(), owner.memory);
    let bytes = owner
        .keys
        .open_mention(
            stable.subject(),
            &citation.aad(&stable).unwrap(),
            citation.sealed_attributes(),
        )
        .unwrap();
    assert_eq!(
        MentionPayload::decode(&bytes).unwrap().resolved_from(),
        Some(quote("Lúna"))
    );
}

#[test]
fn identical_resolved_spelling_adds_no_alias() {
    use brain_metadata::entity::ops::{entity_get, entity_spelling_count};
    let owner = OwnerFixture::with_uploaded_schema();
    owner.seed_source();
    let id = publish_supplier_alias(&owner, "Lúna", 1);
    let txn = owner.db.read_txn().unwrap();
    assert!(entity_get(&txn, &owner.keys, id)
        .unwrap()
        .unwrap()
        .aliases
        .is_empty());
    assert_eq!(entity_spelling_count(&txn, id).unwrap(), 1);
}

#[test]
fn reencoding_the_same_memory_keeps_one_alias() {
    use brain_metadata::entity::ops::{entity_get, entity_spelling_count};
    let owner = OwnerFixture::with_uploaded_schema();
    owner.seed_source();
    let id = publish_supplier_alias(&owner, RESOLVED_SUPPLIER, 1);
    let txn = owner.db.write_txn().unwrap();
    extraction_queue_enqueue(&txn, owner.memory, RECORDED_AT).unwrap();
    txn.commit().unwrap();
    assert_eq!(publish_supplier_alias(&owner, RESOLVED_SUPPLIER, 2), id);
    let txn = owner.db.read_txn().unwrap();
    let entity = entity_get(&txn, &owner.keys, id).unwrap().unwrap();
    assert_eq!(entity.aliases, [RESOLVED_SUPPLIER]);
    assert_eq!(entity_spelling_count(&txn, id).unwrap(), 2);
    assert_eq!(entity.mention_count, 1);
}

#[test]
fn an_alias_claimed_by_another_entity_creates_one_review_proposal() {
    use brain_core::EntityId;
    use brain_metadata::entity::{
        duplicates::{merge_proposals_of, ProposalRule},
        ops::{entity_get, entity_put, MentionWrite},
    };

    let owner = OwnerFixture::with_uploaded_schema();
    owner.seed_source();
    let other = EntityId::new();
    let entity_type = owner.group(REFERENTS).labels[0].entity_type.unwrap();
    let txn = owner.db.write_txn().unwrap();
    entity_put(
        &txn,
        &owner.keys,
        owner.scope,
        other,
        entity_type,
        &MentionWrite::tenant_named(SESSION, MemoryId::NULL, RECORDED_AT, RESOLVED_SUPPLIER),
    )
    .unwrap();
    txn.commit().unwrap();
    let cited = publish_supplier_alias(&owner, RESOLVED_SUPPLIER, 1);
    let txn = owner.db.write_txn().unwrap();
    extraction_queue_enqueue(&txn, owner.memory, RECORDED_AT).unwrap();
    txn.commit().unwrap();
    assert_eq!(publish_supplier_alias(&owner, RESOLVED_SUPPLIER, 2), cited);
    let txn = owner.db.read_txn().unwrap();
    assert_ne!(other, cited);
    assert!(entity_get(&txn, &owner.keys, cited)
        .unwrap()
        .unwrap()
        .aliases
        .is_empty());
    let pending = merge_proposals_of(&txn, cited).unwrap();
    assert_eq!(pending.len(), 1);
    assert_eq!(pending[0].candidate, other);
    assert_eq!(pending[0].rule, ProposalRule::ResolvedAlias);
}

#[test]
fn recall_entity_resolution_finds_a_grounded_alias() {
    use brain_metadata::entity_resolve_scored;
    let owner = OwnerFixture::with_uploaded_schema();
    owner.seed_source();
    let id = publish_supplier_alias(&owner, RESOLVED_SUPPLIER, 1);
    let txn = owner.db.read_txn().unwrap();
    let found =
        entity_resolve_scored(&txn, &owner.keys, owner.scope, RESOLVED_SUPPLIER, 5).unwrap();
    assert_eq!(found.first(), Some(&(id, 0.95)));
}

#[test]
fn uncited_findings_do_not_publish_entities_on_their_own() {
    let owner = OwnerFixture::with_uploaded_schema();
    owner.seed_source();
    let findings = owner.detect_input().complete(owner.matches()).unwrap();
    let output = compose_fixture(&owner, &findings, Vec::new());
    let set = owner
        .prepare(1, SOURCE_REVISION, TURN, findings.value(), output.value())
        .unwrap();
    let derivation = owner.derivation(set);
    let applied = commit_space_derivation(
        owner.db.statement_write_txn().unwrap(),
        &derivation,
        &owner.keys,
        Lsn(3),
    )
    .unwrap();
    assert!(applied.entities().is_empty());
    assert!(matches!(
        applied.extraction_receipt().unwrap().detect(),
        StageState::Completed(_)
    ));
}

#[test]
fn compose_results_can_be_published_when_detection_is_unavailable() {
    let owner = OwnerFixture::with_uploaded_schema();
    owner.seed_source();
    let findings = owner
        .detect_input()
        .complete(Vec::new())
        .unwrap()
        .map_value(|findings| findings.unavailable(DetectFailure::Deferred));
    let output = compose_fixture(&owner, &findings, vec![wire_fact(TURN)]);
    let set = owner
        .prepare(1, SOURCE_REVISION, TURN, findings.value(), output.value())
        .unwrap();
    let derivation = owner.derivation(set);
    let applied = commit_space_derivation(
        owner.db.statement_write_txn().unwrap(),
        &derivation,
        &owner.keys,
        Lsn(3),
    )
    .unwrap();
    assert_eq!(
        applied.extraction_receipt().unwrap().detect(),
        &StageState::Failed(DetectFailure::Deferred)
    );
    assert!(matches!(
        applied.extraction_receipt().unwrap().compose(),
        StageState::Completed(_)
    ));
    let after = owner.db.read_txn().unwrap();
    let (rows, _) = owner.snapshot(&after);
    let (_, rows) = rows.unwrap();
    assert_eq!(rows.assertions()[0].span().slice(TURN).unwrap(), TURN);
    assert_eq!(
        rows.assertions()[0].schema_generation(),
        owner.schema().schema_generation_id()
    );
}

fn candidate(
    owner: &OwnerFixture,
    ordinal: u32,
    predicate_id: PredicateId,
    evidence: CitationRef,
    roles: &[u32],
    times: Vec<ProposedTime>,
) -> ComposedCandidate {
    let surface = quote("supplies");
    let id = ordinal + 1;
    ComposedCandidate {
        ordinal: id,
        outcome: CandidateOutcome::Decoded(
            AssertionCandidate::new(AssertionCandidateParts {
                id,
                text: TURN.into(),
                span: evidence,
                predicate: Some(CandidatePredicate {
                    sense: AssertionPredicate::new(
                        "supply".into(),
                        "supply a component".into(),
                        Some("supplies".into()),
                        Some(surface),
                        "en".into(),
                        PredicateResolution::Declared(predicate_id),
                        TURN,
                    )
                    .unwrap(),
                    citation: Some(CitationRef::Text(surface)),
                }),
                kind: AssertionKind::State,
                roles: [StructuralSlot::Subject, StructuralSlot::Object]
                    .into_iter()
                    .zip(roles)
                    .map(|(slot, &id)| CandidateRole::Slot {
                        slot,
                        value: CandidateSlot::Entity(CandidateEntity::new(
                            CandidateEntityRef::Finding(SpanId(id)),
                            None,
                            false,
                        )),
                    })
                    .collect(),
                circumstances: times
                    .into_iter()
                    .map(|time| CandidateRole::Slot {
                        slot: StructuralSlot::Time,
                        value: CandidateSlot::Time(Box::new(time)),
                    })
                    .collect(),
                polarity: AssertionPolarity::Negative,
                modality: AssertionModality::Possible,
                recurrence: Recurrence::Single,
                property: None,
                attribution: vec![],
                links: vec![],
                nested: false,
                schema_generation: owner.schema().schema_generation_id(),
            })
            .unwrap(),
        ),
    }
}

fn day(day: u8) -> TimePoint {
    TimePoint::Civil(CivilDateTime::new(2040, 3, day, 0, 0, 0, 0).unwrap())
}

fn proposed_time(value: Option<&str>, usage: ProposedTimeUse) -> ProposedTime {
    ProposedTime::new(
        AssertionTime::new(
            Some("2040-03-10".into()),
            Some(quote("2040-03-10")),
            value.map(Into::into),
            TimePrecision::Day,
            Zone::Floating,
            false,
            None,
        )
        .unwrap(),
        usage,
        Some(CitationRef::Finding(SpanId(2))),
    )
    .unwrap()
}

fn absolute() -> ProposedTime {
    proposed_time(Some("2040-03-10"), ProposedTimeUse::Standalone)
}

fn relative(ordinal: u32) -> ProposedTime {
    proposed_time(
        None,
        ProposedTimeUse::Assertion {
            target: CandidateRef::Local(ordinal + 1),
            relation: AnchorRelation::After,
            offset: Some(AnchorOffset::Exact("PT0S".into())),
        },
    )
}

#[test]
fn admission_checks_schema_quotes_and_time_references_and_receipts_every_ordinal() {
    let owner = OwnerFixture::with_uploaded_schema();
    owner.seed_source();
    let findings = owner
        .detect_input()
        .complete(owner.matches())
        .unwrap()
        .into_value();
    let evidence = CitationRef::Text(quote(TURN));
    let pred = owner.predicate();
    let undeclared = PredicateId::from(u32::MAX);
    assert!(owner.schema().predicate(undeclared).is_none());
    let composed = ComposedAssertions::new(
        vec![
            candidate(&owner, 0, pred, evidence, &[0, 1], vec![relative(1)]),
            candidate(&owner, 1, pred, evidence, &[0, 1], vec![absolute()]),
            candidate(&owner, 2, undeclared, evidence, &[0, 1], vec![]),
            candidate(
                &owner,
                3,
                pred,
                evidence,
                &[0],
                vec![proposed_time(None, ProposedTimeUse::Standalone)],
            ),
            candidate(
                &owner,
                4,
                pred,
                CitationRef::Text(invalid_utf8_span()),
                &[0, 1],
                vec![],
            ),
            candidate(&owner, 5, pred, evidence, &[0, 2], vec![]),
            candidate(&owner, 6, pred, evidence, &[0, 1], vec![relative(99)]),
            candidate(&owner, 7, pred, evidence, &[0, 1], vec![relative(8)]),
            candidate(&owner, 8, pred, evidence, &[0, 1], vec![relative(7)]),
            ComposedCandidate {
                ordinal: 10,
                outcome: CandidateOutcome::Rejected(ComposeRefusal::new(
                    ComposeReason::MalformedTime,
                    FactFieldPath::new(9, &[]).unwrap(),
                )),
            },
            candidate(&owner, 10, pred, evidence, &[0, 1], vec![relative(3)]),
            candidate(&owner, 11, pred, evidence, &[1, 0], vec![]),
        ],
        COMPOSE_LIMITS,
    )
    .unwrap();

    let prepared = owner
        .prepare(1, SOURCE_REVISION, TURN, &findings, &composed)
        .unwrap();
    let rows = prepared.rows();
    assert_eq!(rows.source_revision(), SOURCE_REVISION);
    assert_eq!(
        rows.schema_generation_id(),
        owner.schema().schema_generation_id()
    );
    let receipt = rows.receipt();
    let StageState::Completed(detected) = receipt.detect() else {
        panic!("missing detect receipt");
    };
    assert_eq!(detected.as_slice(), findings.as_slice());
    let StageState::Completed(composed_receipt) = receipt.compose() else {
        panic!("missing compose receipt");
    };
    assert_eq!(composed_receipt, &composed.receipt_rows(&findings).unwrap());
    let StageState::Completed(admitted) = receipt.admit() else {
        panic!("missing admission receipt");
    };
    let admitted_id =
        |ordinal: u32| AdmissionDisposition::Admitted(rows.key().assertion_id(ordinal + 1));
    let drop_candidate = AdmissionDisposition::Dropped;
    let expected = [
        admitted_id(0),
        admitted_id(1),
        admitted_id(2),
        admitted_id(3),
        drop_candidate(AdmissionReason::InvalidCitation),
        admitted_id(5),
        drop_candidate(AdmissionReason::InvalidTimeAnchor),
        drop_candidate(AdmissionReason::CyclicReference),
        drop_candidate(AdmissionReason::CyclicReference),
        drop_candidate(AdmissionReason::ComposeRejected(
            ComposeReason::MalformedTime,
        )),
        admitted_id(10),
        admitted_id(11),
    ];
    assert_eq!(
        admitted.outcomes(),
        expected
            .into_iter()
            .enumerate()
            .map(|(ordinal, disposition)| {
                AdmitReceiptRow {
                    ordinal: ordinal as u32 + 1,
                    disposition,
                }
            })
            .collect::<Vec<_>>()
    );
    assert_eq!(
        admitted.downgrades(),
        &[SlotDowngrade {
            ordinal: 6,
            slot: StructuralSlot::Object,
            filler: 1,
            reason: DowngradeReason::MissingEntityEvidence,
        }]
    );

    let [relative, absolute, matched_alias, missing_role, downgraded, failed_anchor, swapped_types] =
        rows.assertions()
    else {
        panic!("assertions must preserve accepted ordinals");
    };
    assert_eq!(
        [
            relative.id(),
            absolute.id(),
            matched_alias.id(),
            missing_role.id(),
            downgraded.id(),
            failed_anchor.id(),
            swapped_types.id(),
        ],
        [1, 2, 3, 4, 6, 11, 12]
    );
    assert_eq!(
        matched_alias.predicate().unwrap().resolution(),
        PredicateResolution::Declared(pred)
    );
    for row in [missing_role, downgraded, swapped_types] {
        assert_eq!(
            row.predicate().unwrap().resolution(),
            PredicateResolution::Open
        );
    }
    let anchor = absolute.time().unwrap().resolve(|_| None);
    let time = relative.time().unwrap();
    assert_eq!(
        time.resolve(|id| (id.ordinal() == absolute.id()).then_some(anchor)),
        AssertionTimeBounds::new(
            AssertionTimeBound::Known(day(11)),
            AssertionTimeBound::Known(day(12))
        )
        .unwrap()
    );
    assert_eq!(time.anchor().unwrap().target().ordinal(), absolute.id());
    assert_eq!(
        failed_anchor.time().unwrap().resolve(|_| None).start(),
        AssertionTimeBound::Unresolved
    );
    let value = downgraded.roles()[1].filler();
    assert_eq!(value.citation, Citation::Span(quote("2040-03-10")));
    assert_eq!(value.value, AssertionValue::Literal("2040-03-10".into()));
    assert_eq!(
        owner.snapshot(&owner.db.read_txn().unwrap()),
        (None, vec![])
    );
    let txn = owner.db.write_txn().unwrap();
    assert_eq!(
        open_text_in_write(&txn, Some(&owner.keys), owner.memory)
            .unwrap()
            .unwrap()
            .as_slice(),
        TURN.as_bytes()
    );
}

#[test]
fn admission_refuses_stale_publication_and_replays_the_atomic_generation() {
    let owner = OwnerFixture::with_uploaded_schema();
    owner.seed_source();
    let findings = owner
        .detect_input()
        .complete(owner.matches())
        .unwrap()
        .into_value();
    let composed = ComposedAssertions::new(
        vec![
            candidate(
                &owner,
                0,
                owner.predicate(),
                CitationRef::Text(quote(TURN)),
                &[0, 1],
                vec![],
            ),
            candidate(
                &owner,
                1,
                owner.predicate(),
                CitationRef::Text(quote(TURN)),
                &[0, 2],
                vec![],
            ),
        ],
        COMPOSE_LIMITS,
    )
    .unwrap();
    let empty = ComposedAssertions::new(Vec::new(), COMPOSE_LIMITS).unwrap();
    for (revision, text) in [
        (SOURCE_REVISION + 1, TURN),
        (SOURCE_REVISION, "changed source"),
    ] {
        assert!(matches!(
            owner.prepare(1, revision, text, &findings, &empty),
            Err(SpaceDerivationError::Assertion(
                OwnerRefusal::StaleSourceRevision
            ))
        ));
    }
    let first = owner.derivation(
        owner
            .prepare(1, SOURCE_REVISION, TURN, &findings, &empty)
            .unwrap(),
    );
    let detected_only = commit_space_derivation(
        owner.db.statement_write_txn().unwrap(),
        &first,
        &owner.keys,
        Lsn(3),
    )
    .unwrap();
    assert!(detected_only.entities().is_empty());
    let before = owner.db.read_txn().unwrap();
    let original = owner.snapshot(&before);
    assert!(original.0.as_ref().unwrap().1.assertions().is_empty());
    assert!(original.1.is_empty());

    let txn = owner.db.write_txn().unwrap();
    extraction_queue_enqueue(&txn, owner.memory, RECORDED_AT).unwrap();
    txn.commit().unwrap();
    let second = owner.derivation(
        owner
            .prepare(2, SOURCE_REVISION, TURN, &findings, &composed)
            .unwrap(),
    );
    let txn = owner.db.statement_write_txn().unwrap();
    let unpublished = apply_space_derivation_in_txn(&txn, &second, &owner.keys, Lsn(4)).unwrap();
    // The declared supply edge. The second fact's bare association between
    // the same pair is not projected beside the stated relation.
    assert_eq!(unpublished.relations().len(), 1);
    assert_eq!(owner.snapshot(&owner.db.read_txn().unwrap()), original);
    drop(txn);
    assert_eq!(owner.snapshot(&owner.db.read_txn().unwrap()), original);

    let applied = commit_space_derivation(
        owner.db.statement_write_txn().unwrap(),
        &second,
        &owner.keys,
        Lsn(4),
    )
    .unwrap();
    let after = owner.db.read_txn().unwrap();
    let published = owner.snapshot(&after);
    let (published_lsn, rows) = published.0.as_ref().unwrap();
    assert_eq!(*published_lsn, Lsn(4));
    assert_eq!(rows.key().generation().get(), 2);
    assert_eq!(rows.assertions().len(), 2);
    assert_eq!(owner.snapshot(&before), original);
    let mut published_relations = published.1.clone();
    let mut applied_relations = applied.relations().to_vec();
    published_relations.sort();
    applied_relations.sort();
    assert_eq!(applied_relations, published_relations);
    // The declared relation is the one of the schema's `supply_link` type;
    // every other relation is a projected link filed under its predicate's
    // own type.
    let is_declared = |relation: &brain_core::Relation| {
        relation_type_get(&after, relation.relation_type)
            .unwrap()
            .unwrap()
            .name
            == "supply_link"
    };
    let declared: Vec<_> = published
        .1
        .iter()
        .map(|id| relation_get(&after, *id).unwrap().unwrap())
        .filter(|relation| is_declared(relation))
        .collect();
    let [relation] = declared.as_slice() else {
        panic!("expected one declared relation: {declared:?}");
    };
    let related: Vec<_> = published
        .1
        .iter()
        .map(|id| relation_get(&after, *id).unwrap().unwrap())
        .filter(|relation| !is_declared(relation))
        .filter_map(|relation| relation.open_label)
        .map(|label| {
            let role = label.role.expect("a projected edge names its role");
            (role.slot(), role.name().map(str::to_owned))
        })
        .collect();
    assert!(related.is_empty(), "{related:?}");
    assert!(detected_only
        .entities()
        .iter()
        .all(|id| applied.entities().contains(id)));
    let [from, to] = rows.assertions()[0].roles() else {
        panic!("expected two entity endpoints");
    };
    let (AssertionValue::Entity { id: from_id, .. }, AssertionValue::Entity { id: to_id, .. }) =
        (&from.filler().value, &to.filler().value)
    else {
        panic!("expected entity endpoint values");
    };
    assert_eq!(
        (from.slot(), to.slot()),
        (StructuralSlot::Subject, StructuralSlot::Object)
    );
    assert_eq!(
        (relation.from_entity, relation.to_entity),
        (*from_id, *to_id)
    );
    assert_eq!(
        (relation.polarity, relation.modality),
        (Polarity::Denied, Modality::Possible)
    );

    let sealed = second.seal_body(&owner.keys).unwrap();
    let recorded = SpaceDerivation::open(
        owner.identity,
        owner.scope.namespace(),
        DerivationOrigin::Extraction {
            memory_id: owner.memory,
        },
        Some(SUBJECT),
        second.stamp(),
        brain_metadata::DerivationSeal {
            bytes: &sealed,
            source_text: Some(TURN),
        },
        &owner.keys,
    )
    .unwrap();
    let different = owner.derivation(
        owner
            .prepare(2, SOURCE_REVISION, TURN, &findings, &empty)
            .unwrap(),
    );
    for delivery in [&recorded, &different] {
        let replay = commit_space_derivation(
            owner.db.statement_write_txn().unwrap(),
            delivery,
            &owner.keys,
            Lsn(4),
        )
        .unwrap();
        assert_eq!(
            replay.outcome(),
            &SpaceDerivationOutcome::ExactRepeat(*applied.outcome().receipt())
        );
        assert_eq!(replay.extraction_receipt(), applied.extraction_receipt());
        assert_eq!(owner.snapshot(&owner.db.read_txn().unwrap()), published);
    }

    assert!(matches!(
        commit_space_derivation(
            owner.db.statement_write_txn().unwrap(),
            &first,
            &owner.keys,
            Lsn(5)
        ),
        Err(SpaceDerivationError::Assertion(
            OwnerRefusal::StaleDerivationGeneration
        ))
    ));
    assert_eq!(owner.snapshot(&owner.db.read_txn().unwrap()), published);
}
