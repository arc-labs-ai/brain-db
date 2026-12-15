#![cfg(target_os = "linux")]

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use brain_core::nodes::assertion::{Modality, Polarity, SlotRole};
use brain_core::nodes::assertion_derivation::{
    AdmissionDisposition, AdmissionReason, AdmitReceiptRow, AssertionCandidate,
    AssertionCandidateParts, AssertionSchema, AssertionSetRows, CandidateEntity,
    CandidateEntityRef, CandidateOutcome, CandidatePredicate, CandidateRef, CandidateRole,
    CandidateSlot, CitationRef, ComposeDisposition, ComposeFailure, ComposeLimits, ComposeReason,
    ComposeReceiptRow, ComposeWindowFailure, ComposedAssertions, ComposedCandidate,
    DerivationAttemptContext, DerivationGeneration, DerivationKey, DetectFailure, DetectedMatch,
    DetectedSpans, DowngradeReason, ProposedTime, ProposedTimeUse, SlotDowngrade, SpanId,
    StageState, TimeRejectionPath, MAX_DERIVATION_CANDIDATES,
};
use brain_core::nodes::source_context::SourceIdentity;
use brain_core::nodes::{
    AnchorOffset, AnchorRelation, AssertionKind, AssertionPredicate, AssertionTime,
    AssertionTimeBound, AssertionTimeBounds, AttributionBasis, Citation, CreatedAt, LinkKind,
    Modality as AssertionModality, Polarity as AssertionPolarity, PredicateResolution,
    QuantityValue, Question, Recurrence, SourceContext, SourceContextParts, StructuralSlot,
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
    compose_windows, ComposeInput, ComposePort, ComposeStageLimits, ComposeWindowLimits,
    DetectInput, DetectLimits, DetectPort,
};
use brain_extractors::framework::item::composition;
use brain_extractors::llm::{LlmComposer, ResponseSchema};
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
    AdmissionInput, DerivationOrigin, DerivationSettlement, MetadataDb, OwnerRefusal,
    PreparedAssertionSet, RowScope, SpaceAssertionTable, SpaceDerivation, SpaceDerivationError,
    SpaceDerivationOutcome,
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
        SpaceDerivation::new(
            self.identity,
            self.scope.namespace(),
            DerivationOrigin::Extraction {
                memory_id: self.memory,
            },
            Some(SUBJECT),
            SESSION,
            RECORDED_AT,
            DerivationSettlement::Assertions(set),
        )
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

#[test]
fn detect_runs_uploaded_prompt_groups_and_preserves_overlapping_typed_spans() {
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

    let mut expected = [
        (owner.group(REFERENTS).labels[0].id, 0.95),
        (owner.group(DATES).labels[0].id, 0.9),
    ];
    expected.sort_unstable_by_key(|(label, _)| *label);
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
    assert_eq!(
        actual,
        [
            (SpanId(0), expected[0].0, "Lúna", expected[0].1),
            (SpanId(1), expected[1].0, "Lúna", expected[1].1),
        ]
    );
}

#[test]
fn detection_only_spans_keep_open_type_evidence_and_yield_to_user_types() {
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
        let finding = findings
            .value()
            .as_slice()
            .iter()
            .find(|row| row.label == generic.id)
            .unwrap();
        let mut candidate = wire_relation(TURN, TURN, quote("supplies"), owner.predicate(), 1, 0);
        candidate["predicate"]["resolution"] = json!("open");
        candidate["roles"] = json!([
            {"slot": "subject", "value": {"entity": {
                "span_id": finding.id.0,
                "proposed_type": {"base_form": "vendor", "definition": "supplier of a component"}
            }}}
        ]);
        candidate["schema_generation"] = json!(owner
            .schema()
            .schema_generation_id()
            .as_bytes()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>());
        let input = ComposeInput::new(
            TURN,
            None,
            &findings,
            owner.schema(),
            deadline(),
            ComposeStageLimits {
                max_document_bytes: 8192,
                candidates: COMPOSE_LIMITS,
            },
        )
        .unwrap();
        let mut oversized = candidate.clone();
        oversized["id"] = json!(2);
        oversized["roles"][0]["value"]["entity"]["proposed_type"]["base_form"] =
            json!("é".repeat(brain_core::nodes::assertion::MAX_PREDICATE_LEMMA_BYTES));
        let composed = composition::decode(
            input,
            &json!({"candidates": [candidate, oversized]}).to_string(),
        )
        .unwrap();
        assert!(matches!(
            composed.value().as_slice()[1].outcome,
            CandidateOutcome::Rejected(ComposeReason::InvalidSlot)
        ));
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
            (!typed_detection).then_some("vendor")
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
    predicate: PredicateId,
    calls: AtomicUsize,
}

impl LlmClient for ProviderScript {
    fn complete<'a>(&'a self, request: LlmRequest) -> LlmFuture<'a> {
        Box::pin(async move {
            self.calls.fetch_add(1, Ordering::Relaxed);
            let [message] = request.messages.as_slice() else {
                panic!("expected one utterance");
            };
            let prompt: Value = serde_json::from_str(&message.content).unwrap();
            assert_eq!(prompt["utterance"], TURN);
            assert_eq!(prompt["source"], Value::Null);
            assert!(prompt.get("window").is_none());
            let findings = prompt["findings"].as_array().unwrap();
            assert_eq!(findings.len(), 3);
            for (id, text) in ["Lúna", "R7", "2040-03-10"].into_iter().enumerate() {
                let citation = quote(text);
                assert_eq!(findings[id]["span_id"], id);
                assert_eq!(findings[id]["text"], text);
                assert_eq!(findings[id]["start"], citation.start());
                assert_eq!(findings[id]["end"], citation.end());
            }
            let [predicate] = prompt["predicates"].as_array().unwrap().as_slice() else {
                panic!("expected only the uploaded predicate");
            };
            assert_eq!(predicate["key"], PREDICATE);
            assert_eq!(predicate["id"], json!(self.predicate));
            assert_eq!(predicate["relation"]["from_role"], json!(SlotRole::new(0)));
            assert_eq!(predicate["relation"]["to_role"], json!(SlotRole::new(1)));
            let contract = request.response_schema.as_ref().unwrap();
            let [system] = request.system_blocks.as_slice() else {
                panic!("expected one composition instruction");
            };
            let (instruction, schema) =
                system.text.split_once("\nResponse JSON Schema:\n").unwrap();
            assert!(instruction.contains("unique positive id"));
            assert!(instruction.contains("attribution chain"));
            assert!(instruction.contains("compatible role values"));
            assert!(instruction.contains("recurrence independent of modality"));
            assert!(instruction.contains("created_at as the anchor target"));
            assert_eq!(
                predicate["definition"],
                "Supply from a supplier to a component."
            );
            assert_eq!(predicate["aliases"], json!(["provides"]));
            let candidate = &contract["$defs"]["candidate"]["properties"];
            assert!(candidate["text"].is_object());
            assert!(candidate["span"].is_object());
            assert!(candidate["kind"].is_object());
            assert!(candidate["recurrence"].is_object());
            assert!(candidate["predicate"].is_object());
            assert_eq!(serde_json::from_str::<Value>(schema).unwrap(), *contract);
            let mut response = self.response.clone();
            for row in response["candidates"].as_array_mut().unwrap() {
                row["schema_generation"] = prompt["schema_generation"].clone();
            }
            Ok(LlmResponse {
                content: response.to_string(),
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
        "scripted-provider"
    }

    fn model_id_hash(&self) -> u64 {
        brain_llm::client::model_id_hash(self.model())
    }
}

fn wire_relation(
    source: &str,
    evidence: &str,
    predicate_span: Span,
    predicate: PredicateId,
    id: u32,
    object: u32,
) -> Value {
    json!({
        "id": id, "text": evidence, "span": quote_in(source, evidence), "kind": "state",
        "predicate": {"base_form": "supply", "definition": "supply a component",
            "text": "supplies", "span": predicate_span, "lang": "en",
            "resolution": {"declared": predicate}},
        "roles": [{"slot": "subject", "value": {"entity": {"span_id": 0}}},
                  {"slot": "object", "value": {"entity": {"span_id": object}}}],
        "circumstances": [], "polarity": "positive", "modality": "actual", "recurrence": "single",
        "attribution": [], "links": [], "nested": false
    })
}

fn wire_time(text: &str, span: Value, value: Option<&str>, anchor: Value) -> Value {
    json!({"slot": "time", "value": {"time": {
        "text": text, "span": span, "value": value, "precision": "day",
        "zone": "floating", "approximate": false, "anchor": anchor
    }}})
}

fn compose(owner: &OwnerFixture, candidates: Vec<Value>) -> (ComposedAssertions, DetectedSpans) {
    let findings = owner.detect_input().complete(owner.matches()).unwrap();
    let input = ComposeInput::new(
        TURN,
        None,
        &findings,
        owner.schema(),
        deadline(),
        ComposeStageLimits {
            max_document_bytes: 8192,
            candidates: COMPOSE_LIMITS,
        },
    )
    .unwrap();
    let scripted = Arc::new(ProviderScript {
        response: json!({"candidates": candidates}),
        predicate: owner.predicate(),
        calls: AtomicUsize::new(0),
    });
    let resolver = FixedResolver::new(scripted.clone());
    let output = block_on(LlmComposer::new(&resolver, "fixture", None).compose(input)).unwrap();
    assert_eq!(scripted.calls.load(Ordering::Relaxed), 1);
    assert_eq!(
        output.schema_generation_id(),
        owner.schema().schema_generation_id()
    );
    (output.into_value(), findings.into_value())
}

#[test]
fn compose_grounds_ordered_relationship_roles_and_receipts_malformed_time() {
    let owner = OwnerFixture::with_uploaded_schema();
    let relation = wire_relation(
        TURN,
        "Lúna supplies R7",
        quote("supplies"),
        owner.predicate(),
        1,
        1,
    );
    let mut malformed = relation.clone();
    malformed["id"] = json!(2);
    malformed["circumstances"] = json!([wire_time(
        "2040-03-10",
        json!({"span_id": 2}),
        None,
        json!({"target": "created_at", "relation": "after", "offset": -1})
    )]);
    let (composed, findings) = compose(&owner, vec![relation, malformed]);
    let receipt = composed.receipt_rows(&findings).unwrap();
    assert_eq!(receipt.used(), &[SpanId(0), SpanId(1)]);
    assert_eq!(receipt.unused(), &[SpanId(2)]);
    assert_eq!(
        receipt.outcomes(),
        &[
            ComposeReceiptRow {
                ordinal: 1,
                outcome: ComposeDisposition::Decoded
            },
            ComposeReceiptRow {
                ordinal: 2,
                outcome: ComposeDisposition::Rejected(ComposeReason::MalformedTimeAt(
                    TimeRejectionPath::for_field("anchor.offset")
                ))
            },
        ]
    );

    let CandidateOutcome::Decoded(candidate) = &composed.as_slice()[0].outcome else {
        panic!("expected grounded relationship");
    };
    let parts = candidate.parts();
    let predicate = parts.predicate.as_ref().unwrap();
    assert_eq!(
        predicate.sense.resolution(),
        PredicateResolution::Declared(owner.predicate())
    );
    assert_eq!(predicate.sense.span(), Some(quote("supplies")));
    assert_eq!(parts.kind, AssertionKind::State);
    assert_eq!(parts.polarity, AssertionPolarity::Positive);
    assert_eq!(parts.modality, AssertionModality::Actual);
    assert_eq!(parts.text.as_ref(), "Lúna supplies R7");
    assert_eq!(
        parts.span.verify(&findings, TURN).unwrap().text(),
        "Lúna supplies R7"
    );
    let grounded = parts
        .roles
        .iter()
        .map(|role| {
            (
                role.slot(),
                role.value()
                    .citation()
                    .unwrap()
                    .verify(&findings, TURN)
                    .unwrap()
                    .text(),
            )
        })
        .collect::<Vec<_>>();
    assert_eq!(
        grounded,
        [
            (StructuralSlot::Subject, "Lúna"),
            (StructuralSlot::Object, "R7")
        ]
    );
}

#[test]
fn compose_reports_an_empty_candidate_batch_as_a_miss() {
    let owner = OwnerFixture::with_uploaded_schema();
    let (composed, findings) = compose(&owner, Vec::new());
    let receipt = composed.receipt_rows(&findings).unwrap();
    assert!(receipt.outcomes().is_empty());
    assert!(receipt.used().is_empty());
    assert_eq!(receipt.unused(), &[SpanId(0), SpanId(1), SpanId(2)]);
}

#[test]
fn compose_distinguishes_entity_evidence_from_cited_time_and_literals() {
    let owner = OwnerFixture::with_uploaded_schema();
    let mut relation = wire_relation(
        TURN,
        "Lúna supplies R7",
        quote("supplies"),
        owner.predicate(),
        1,
        1,
    );
    relation["circumstances"] = json!([wire_time(
        "2040-03-10",
        json!({"span_id": 2}),
        Some("2040-03-10"),
        Value::Null
    )]);
    let mut temporal_finding = relation.clone();
    temporal_finding["id"] = json!(2);
    temporal_finding["roles"][1]["value"] = json!({"entity": {"span_id": 2}});
    let mut temporal_literal = relation.clone();
    temporal_literal["id"] = json!(3);
    temporal_literal["roles"][1]["value"] = json!({
        "literal": {"citation": quote("2040-03-10"), "text": "2040-03-10"}
    });
    let (composed, findings) = compose(&owner, vec![relation, temporal_finding, temporal_literal]);
    let [first, second, third] = composed.as_slice() else {
        panic!("{composed:?}");
    };
    let CandidateOutcome::Decoded(grounded) = &first.outcome else {
        panic!("{first:?}");
    };
    for (id, role) in grounded.parts().roles.iter().enumerate() {
        assert!(matches!(role.value(), CandidateSlot::Entity(entity)
            if entity.reference == CandidateEntityRef::Finding(SpanId(id as u32))));
    }
    assert_eq!(
        composed.receipt_rows(&findings).unwrap().used(),
        &[SpanId(0), SpanId(1), SpanId(2)]
    );
    assert_eq!(
        second.outcome,
        CandidateOutcome::Rejected(ComposeReason::MalformedCitation)
    );
    let CandidateOutcome::Decoded(cited_literal) = &third.outcome else {
        panic!("{third:?}");
    };
    assert!(matches!(
        cited_literal.parts().roles[1].value(),
        CandidateSlot::Literal { text, .. } if text.as_ref() == "2040-03-10"
    ));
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
                        value: CandidateSlot::Entity(CandidateEntity {
                            reference: CandidateEntityRef::Finding(SpanId(id)),
                            proposed_type: None,
                            unnamed: false,
                        }),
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
                outcome: CandidateOutcome::Rejected(ComposeReason::MalformedTime),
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
    assert_eq!(detected_only.entities().len(), 2);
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
    let [relation_id] = published.1.as_slice() else {
        panic!("expected one canonical relation");
    };
    assert_eq!(applied.relations(), &[*relation_id]);
    assert!(detected_only
        .entities()
        .iter()
        .all(|id| applied.entities().contains(id)));
    let relation = relation_get(&after, *relation_id).unwrap().unwrap();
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
        RECORDED_AT,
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

const LONG_TURN: &str =
    "Lúna supplies R7 on 2040-03-10. The weather turned unexpectedly. It supplies Q8 the next day.";

const CONTRACT_TURN: &str =
    "Lúna supplies R7: 5–6 crates, 2040-03-10. Llegará mañana. Avis de dépôt pour le lot R7.";
const CONTRACT_WINDOWS: [&str; 3] = [
    "Lúna supplies R7: 5–6 crates, 2040-03-10. ",
    "Llegará mañana. ",
    "Avis de dépôt pour le lot R7.",
];

struct ContractProvider {
    predicate: PredicateId,
    clock: Value,
    replies: [Vec<(Value, bool)>; 3],
    calls: AtomicUsize,
}

impl LlmClient for ContractProvider {
    fn complete(&self, request: LlmRequest) -> LlmFuture<'_> {
        Box::pin(async move {
            self.calls.fetch_add(1, Ordering::Relaxed);
            let prompt: Value = serde_json::from_str(&request.messages[0].content).unwrap();
            let utterance = prompt["utterance"].as_str().unwrap();
            let window = CONTRACT_WINDOWS
                .iter()
                .position(|text| *text == utterance)
                .unwrap();
            assert_eq!(
                prompt["window"]["start"],
                quote_in(CONTRACT_TURN, utterance).start()
            );
            if self.clock.is_null() {
                assert_eq!(prompt["source"], Value::Null);
            } else {
                assert_eq!(prompt["source"]["created_at"], self.clock);
                assert!(prompt["source"].get("ingested_at").is_none());
                assert!(prompt["source"].get("said_at").is_none());
            }
            let [predicate] = prompt["predicates"].as_array().unwrap().as_slice() else {
                panic!("expected only the uploaded predicate");
            };
            assert_eq!(predicate["id"], json!(self.predicate));
            assert_eq!(predicate["key"], PREDICATE);
            assert_eq!(predicate["aliases"], json!(["provides"]));
            assert_eq!(
                predicate["definition"],
                "Supply from a supplier to a component."
            );
            assert_eq!(predicate["roles"][0]["slot"], "subject");
            assert_eq!(predicate["roles"][1]["slot"], "object");
            assert!(predicate["roles"][0]["value_kinds"][0]["entity_type"].is_number());
            assert!(predicate["roles"][1]["value_kinds"][0]["entity_type"].is_number());

            let contract = request.response_schema.unwrap();
            let (instruction, printed_schema) = request.system_blocks[0]
                .text
                .split_once("\nResponse JSON Schema:\n")
                .unwrap();
            for descriptor in [
                "absolute half-open UTF-8 byte offsets",
                "attribution chain",
                "alias first, then by definition and compatible role values",
                "open resolution when no declaration fits",
                "null predicate, cited literal content and any grounded about topics",
                "Mark a proposition as nested",
                "created_at as the anchor target",
                "Add window.start to byte offsets",
            ] {
                assert!(instruction.contains(descriptor), "{descriptor}");
            }
            assert_eq!(
                serde_json::from_str::<Value>(printed_schema).unwrap(),
                contract
            );
            assert_eq!(
                contract["properties"]["candidates"]["maxItems"],
                prompt["max_candidates"]
            );
            let defs = &contract["$defs"];
            assert_eq!(
                defs["candidate"]["properties"]["schema_generation"]["enum"],
                json!([prompt["schema_generation"]])
            );
            assert_eq!(
                defs["predicate"]["properties"]["resolution"]["anyOf"][1]["properties"]["declared"]
                    ["enum"],
                json!([self.predicate])
            );
            assert_eq!(
                defs["time"]["properties"]["anchor"]["anyOf"][0]["properties"]["target"]["anyOf"]
                    [1]["enum"],
                json!(["created_at"])
            );
            let schema = ResponseSchema::compile(contract).unwrap();
            let rows: Vec<_> = self.replies[window]
                .iter()
                .map(|(row, schema_valid)| {
                    let mut row = row.clone();
                    row["schema_generation"] = prompt["schema_generation"].clone();
                    let doc = json!({"candidates": [row]});
                    let validated = schema.validate(&doc.to_string());
                    if *schema_valid {
                        assert_eq!(validated.unwrap(), doc);
                    } else {
                        assert!(validated.is_err(), "{doc}");
                    }
                    row
                })
                .collect();
            Ok(LlmResponse {
                content: json!({"candidates": rows}).to_string(),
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
        "scripted-provider"
    }

    fn model_id_hash(&self) -> u64 {
        brain_llm::client::model_id_hash(self.model())
    }
}

fn compose_contract_windows(
    owner: &OwnerFixture,
    source: Option<&SourceContext>,
    max_candidates: usize,
    replies: [Vec<(Value, bool)>; 3],
) -> (ComposedAssertions, DetectedSpans) {
    let findings = DetectInput {
        text: CONTRACT_TURN,
        ..owner.detect_input()
    }
    .complete(
        owner
            .matches()
            .into_iter()
            .map(|mut finding| {
                finding.span = quote_in(CONTRACT_TURN, finding.span.slice(TURN).unwrap());
                finding
            })
            .collect(),
    )
    .unwrap();
    let input = ComposeInput::new(
        CONTRACT_TURN,
        source,
        &findings,
        owner.schema(),
        deadline(),
        ComposeStageLimits {
            max_document_bytes: 8192,
            candidates: ComposeLimits {
                max_candidates,
                ..COMPOSE_LIMITS
            },
        },
    )
    .unwrap();
    let clock = source.map_or(Value::Null, |_| {
        json!({"value": {"civil": CivilDateTime::new(2040, 3, 9, 0, 0, 0, 0).unwrap()},
            "precision": TimePrecision::Day, "zone": "floating"})
    });
    let script = Arc::new(ContractProvider {
        predicate: owner.predicate(),
        clock,
        replies,
        calls: AtomicUsize::new(0),
    });
    let resolver = FixedResolver::new(script.clone());
    let composed = block_on(compose_windows(
        &LlmComposer::new(&resolver, "fixture", None),
        input,
        ComposeWindowLimits::new(42, 3, 2),
        Duration::from_secs(30),
        |_| std::future::pending(),
    ))
    .unwrap();
    assert_eq!(script.calls.load(Ordering::Relaxed), CONTRACT_WINDOWS.len());
    assert_eq!(
        composed.schema_generation_id(),
        owner.schema().schema_generation_id()
    );
    (composed.into_value(), findings.into_value())
}

fn contract_relation(owner: &OwnerFixture) -> Value {
    let mut row = wire_relation(
        CONTRACT_TURN,
        CONTRACT_WINDOWS[0].trim_end(),
        quote_in(CONTRACT_TURN, "supplies"),
        owner.predicate(),
        41,
        1,
    );
    for role in row["roles"].as_array_mut().unwrap() {
        role["value"]["entity"]["proposed_type"] = Value::Null;
    }
    row
}

fn contract_fragment(id: u32, text: &str) -> Value {
    let span = quote_in(CONTRACT_TURN, text);
    json!({
        "id": id, "text": text, "span": span, "kind": "state", "predicate": null,
        "roles": [{"slot": "content", "question": null,
            "value": {"literal": {"text": text, "citation": span}}}],
        "circumstances": [], "polarity": "positive", "modality": "actual", "recurrence": "single",
        "attribution": [], "links": [], "nested": false
    })
}

fn contract_arrival(id: u32) -> Value {
    let mut row = contract_fragment(id, CONTRACT_WINDOWS[1].trim_end());
    row["kind"] = json!("event");
    row["predicate"] = json!({"base_form": "llegar", "definition": "alcanzar el destino",
        "text": "Llegará", "span": quote_in(CONTRACT_TURN, "Llegará"), "lang": "es",
        "resolution": "open"});
    row["roles"] = json!([]);
    row
}

#[test]
fn compose_contract_agrees_across_windows() {
    let owner = OwnerFixture::with_uploaded_schema();
    let source = SourceContext::new(
        SourceContextParts {
            created_at: Some(
                CreatedAt::new(day(9), TimePrecision::Day, Some(Zone::Floating)).unwrap(),
            ),
            creator: Some(SourceIdentity::new("Lúna".into()).unwrap()),
            submitter: None,
            audience: Vec::new(),
            source: None,
            attachments: Vec::new(),
            lang: Some("en".into()),
            region: None,
            segments: Vec::new(),
        },
        CONTRACT_TURN,
    )
    .unwrap();
    let span = |text| quote_in(CONTRACT_TURN, text);
    let mut supply = contract_relation(&owner);
    supply["roles"].as_array_mut().unwrap().push(json!({
        "slot": "content", "question": {"which": "quantity"},
        "value": {"assertion": {"id": 9, "citation": span("5–6 crates")}}
    }));
    supply["circumstances"] = json!([
        {"slot": "quantity", "value": {"quantity": {
            "range": {"low": "5", "high": "6"}, "unit": {"text": "crates", "code": null},
            "property": "crate count", "of": {"role": "object"}, "approximate": false,
            "subset_of": null, "inferred": false, "derived": false,
            "spans": {"value": span("5–6"), "unit": span("crates"), "of": span("R7")},
            "citation": span("5–6 crates")
        }}},
        wire_time("2040-03-10", json!({"span_id": 2}), Some("2040-03-10"), Value::Null),
    ]);
    supply["attribution"] = json!([
        {"agent": {"entity": {"span_id": 0}}, "basis": "observed", "span": span("Lúna")},
        {"agent": "creator", "basis": "reported", "span": null}
    ]);
    supply["links"] = json!([{"kind": "supports", "target": 9}]);
    let mut nested = contract_fragment(9, "5–6 crates");
    nested["nested"] = json!(true);
    let mut arrival = contract_arrival(1);
    arrival["circumstances"] = json!([wire_time(
        "mañana",
        json!(span("mañana")),
        None,
        json!({"target": "created_at", "relation": "after", "offset": {"exact": "P1D"}}),
    )]);
    let mut fragment = contract_fragment(1, CONTRACT_WINDOWS[2]);
    fragment["roles"].as_array_mut().unwrap().push(json!({
        "slot": "about", "value": {"entity": {"span_id": 1, "proposed_type": null}}
    }));
    let (composed, findings) = compose_contract_windows(
        &owner,
        Some(&source),
        4,
        [
            vec![(supply, true), (nested, true)],
            vec![(arrival, true)],
            vec![(fragment, true)],
        ],
    );
    let receipt = composed.receipt_rows(&findings).unwrap();
    assert!(receipt.window_failures().is_empty());
    assert_eq!(receipt.used(), &[SpanId(0), SpanId(1), SpanId(2)]);
    let [supply, nested, arrival, fragment] = composed.as_slice() else {
        panic!("{composed:?}");
    };
    fn parts(row: &ComposedCandidate) -> &AssertionCandidateParts {
        match &row.outcome {
            CandidateOutcome::Decoded(candidate) => candidate.parts(),
            CandidateOutcome::Rejected(reason) => {
                panic!("proposal {} refused: {reason}", row.ordinal)
            }
        }
    }
    let supply = parts(supply);
    assert_eq!(
        supply.predicate.as_ref().unwrap().sense.resolution(),
        PredicateResolution::Declared(owner.predicate())
    );
    assert!(matches!(&supply.roles[2], CandidateRole::Content {
        question: Some(Question::Which(StructuralSlot::Quantity)),
        value: CandidateSlot::Assertion { target: CandidateRef::Local(id), .. }
    } if *id == nested.ordinal));
    assert_eq!(supply.links[0].kind, LinkKind::Supports);
    assert_eq!(supply.links[0].target, CandidateRef::Local(nested.ordinal));
    assert_eq!(
        supply
            .attribution
            .iter()
            .map(|step| step.basis)
            .collect::<Vec<_>>(),
        [AttributionBasis::Observed, AttributionBasis::Reported]
    );
    let CandidateSlot::Quantity { value, .. } = supply.circumstances[0].value() else {
        panic!("expected a quantity");
    };
    assert_eq!(
        value.parts().value,
        QuantityValue::Range {
            low: "5".into(),
            high: "6".into()
        }
    );
    assert_eq!(
        value.parts().spans.value,
        Some(CitationRef::Text(span("5–6")))
    );
    assert_eq!(value.parts().unit.text.as_ref(), "crates");
    assert_eq!(
        value.parts().spans.unit,
        Some(CitationRef::Text(span("crates")))
    );
    assert_eq!(value.parts().spans.of, Some(CitationRef::Text(span("R7"))));
    let CandidateSlot::Time(absolute) = supply.circumstances[1].value() else {
        panic!("expected absolute time");
    };
    assert_eq!(absolute.value().value(), Some("2040-03-10"));
    assert_eq!(absolute.citation(), Some(CitationRef::Finding(SpanId(2))));
    assert_eq!(absolute.usage(), &ProposedTimeUse::Standalone);
    assert!(parts(nested).nested);
    let arrival = parts(arrival);
    assert_eq!(
        arrival.predicate.as_ref().unwrap().sense.resolution(),
        PredicateResolution::Open
    );
    let CandidateSlot::Time(time) = arrival.circumstances[0].value() else {
        panic!("expected source-relative time");
    };
    assert_eq!(time.value().span(), Some(span("mañana")));
    assert_eq!(
        time.usage(),
        &ProposedTimeUse::CreatedAt {
            relation: AnchorRelation::After,
            offset: Some(AnchorOffset::Exact("P1D".into()))
        }
    );
    let fragment = parts(fragment);
    assert!(fragment.predicate.is_none());
    assert!(
        matches!(fragment.roles[0].value(), CandidateSlot::Literal { text, .. }
        if text.as_ref() == CONTRACT_WINDOWS[2])
    );
    assert!(
        matches!(fragment.roles[1].value(), CandidateSlot::Entity(entity)
        if entity.reference == CandidateEntityRef::Finding(SpanId(1)))
    );
}

#[test]
fn compose_contract_receipts_bad_rows() {
    let owner = OwnerFixture::with_uploaded_schema();
    owner.seed_source_text(CONTRACT_TURN);
    let good = contract_arrival(1);
    let mut legacy = contract_arrival(2);
    legacy["aspect"] = json!("episodic");
    let mut wrong_shape = contract_arrival(3);
    wrong_shape["roles"] = json!([{"slot": "content", "question": null, "value": {"literal": []}}]);
    let mut wrong_span = contract_arrival(4);
    let span = quote_in(CONTRACT_TURN, "á");
    wrong_span["span"] = json!({"start": span.start() + 1, "end": span.end()});
    let mut missing_finding = contract_arrival(5);
    missing_finding["roles"] = json!([{"slot": "subject", "value": {
        "entity": {"span_id": 99, "proposed_type": null}
    }}]);
    let mut missing_assertion = contract_arrival(6);
    missing_assertion["roles"] = json!([{"slot": "content", "question": "whether", "value": {
        "assertion": {"id": 99, "citation": quote_in(CONTRACT_TURN, "mañana")}
    }}]);
    let mut legacy_predicate = contract_arrival(7);
    legacy_predicate["predicate"]["lemma"] = json!("llegar");
    let (composed, findings) = compose_contract_windows(
        &owner,
        None,
        8,
        [
            vec![(contract_relation(&owner), true)],
            vec![
                (good, true),
                (legacy, false),
                (wrong_shape, false),
                (wrong_span, true),
                (missing_finding, true),
                (missing_assertion, true),
                (legacy_predicate, false),
            ],
            vec![(contract_fragment(1, CONTRACT_WINDOWS[2]), true)],
        ],
    );
    let prepared = owner
        .prepare(1, SOURCE_REVISION, CONTRACT_TURN, &findings, &composed)
        .unwrap();
    let derivation = owner.derivation(prepared);
    commit_space_derivation(
        owner.db.statement_write_txn().unwrap(),
        &derivation,
        &owner.keys,
        Lsn(3),
    )
    .unwrap();
    let txn = owner.db.read_txn().unwrap();
    let (_, rows) =
        SpaceAssertionTable::for_generation(owner.identity, owner.scope.namespace(), &owner.keys)
            .read(&txn, owner.memory, Some(SUBJECT), CONTRACT_TURN)
            .unwrap()
            .unwrap();
    let (StageState::Completed(compose), StageState::Completed(admit)) =
        (rows.receipt().compose(), rows.receipt().admit())
    else {
        panic!("expected completed stage receipts");
    };
    let stride = MAX_DERIVATION_CANDIDATES as u32;
    assert_eq!(
        rows.assertions()
            .iter()
            .map(|row| row.id())
            .collect::<Vec<_>>(),
        [1, stride + 1]
    );
    let decoded = ComposeDisposition::Decoded;
    let rejected = ComposeDisposition::Rejected;
    let drop = AdmissionDisposition::Dropped;
    let accepted = |ordinal| AdmissionDisposition::Admitted(rows.key().assertion_id(ordinal));
    let malformed = |reason| {
        (
            rejected(reason),
            drop(AdmissionReason::ComposeRejected(reason)),
        )
    };
    let expected = [
        (1, (decoded, accepted(1))),
        (stride + 1, (decoded, accepted(stride + 1))),
        (stride + 2, malformed(ComposeReason::MalformedCandidate)),
        (stride + 3, malformed(ComposeReason::InvalidSlot)),
        (stride + 4, malformed(ComposeReason::MalformedCitation)),
        (stride + 5, malformed(ComposeReason::MalformedCitation)),
        (
            stride + 6,
            (decoded, drop(AdmissionReason::InvalidReference)),
        ),
        (stride + 7, malformed(ComposeReason::MalformedCandidate)),
    ];
    assert_eq!(
        compose.outcomes(),
        expected.map(|(ordinal, (outcome, _))| ComposeReceiptRow { ordinal, outcome })
    );
    assert_eq!(
        admit.outcomes(),
        expected.map(|(ordinal, (_, disposition))| AdmitReceiptRow {
            ordinal,
            disposition
        })
    );
    assert_eq!(
        compose.window_failures(),
        &[ComposeWindowFailure {
            window: 2,
            span: quote_in(CONTRACT_TURN, CONTRACT_WINDOWS[2]),
            reason: ComposeFailure::LimitExceeded
        }]
    );
}

struct WindowProvider {
    predicate: PredicateId,
    source: Value,
    prompts: Mutex<Vec<Value>>,
    overlap: tokio::sync::Barrier,
}

impl LlmClient for WindowProvider {
    fn complete(&self, request: LlmRequest) -> LlmFuture<'_> {
        Box::pin(async move {
            let prompt: Value = serde_json::from_str(&request.messages[0].content).unwrap();
            let utterance = prompt["utterance"].as_str().unwrap();
            assert_eq!(prompt["source"], self.source);
            assert_eq!(
                prompt["window"]["start"],
                LONG_TURN.find(utterance).unwrap()
            );
            self.prompts.lock().unwrap().push(prompt.clone());
            let first = utterance.starts_with("Lúna");
            if !first {
                // Both later windows must start before either one can complete.
                self.overlap.wait().await;
                if utterance.starts_with("The weather") {
                    return std::future::pending().await;
                }
            }
            let (evidence, object, time) = if first {
                assert_eq!(prompt["window"]["entities"], json!([]));
                assert_eq!(prompt["window"]["times"], json!([]));
                assert_eq!(prompt["findings"].as_array().unwrap().len(), 3);
                (
                    "Lúna supplies R7",
                    1,
                    wire_time(
                        "2040-03-10",
                        json!({"span_id": 2}),
                        Some("2040-03-10"),
                        Value::Null,
                    ),
                )
            } else {
                let entities = prompt["window"]["entities"].as_array().unwrap();
                assert!(entities
                    .iter()
                    .any(|item| item["span_id"] == 0 && item["text"] == "Lúna"));
                assert_eq!(prompt["findings"].as_array().unwrap().len(), 1);
                assert_eq!(prompt["findings"][0]["span_id"], 3);
                let anchor = prompt["window"]["times"][0]["assertion_id"]
                    .as_u64()
                    .unwrap();
                assert_eq!(
                    prompt["window"]["times"][0]["start"]["known"]["civil"]["day"],
                    10
                );
                (
                    "It supplies Q8",
                    3,
                    wire_time(
                        "the next day",
                        json!(quote_in(LONG_TURN, "the next day")),
                        None,
                        json!({"target": anchor, "relation": "after", "offset": {"exact": "PT0S"}}),
                    ),
                )
            };
            let predicate_span = quote_in(utterance, "supplies");
            let base = prompt["window"]["start"].as_u64().unwrap() as u32;
            let predicate_span =
                Span::new(base + predicate_span.start(), base + predicate_span.end()).unwrap();
            let mut row = wire_relation(
                LONG_TURN,
                evidence,
                predicate_span,
                self.predicate,
                1,
                object,
            );
            row["circumstances"] = json!([time]);
            row["schema_generation"] = prompt["schema_generation"].clone();
            Ok(LlmResponse {
                content: json!({"candidates": [row]}).to_string(),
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
        "window-script"
    }

    fn model_id_hash(&self) -> u64 {
        brain_llm::client::model_id_hash(self.model())
    }
}

#[tokio::test]
async fn chunked_compose_admits_surviving_windows_and_persists_the_failed_window() {
    let owner = OwnerFixture::with_uploaded_schema();
    owner.seed_source_text(LONG_TURN);
    let matches = owner.matches().into_iter().chain([DetectedMatch {
        label: owner.group(REFERENTS).labels[1].id,
        span: quote_in(LONG_TURN, "Q8"),
        score: 0.9,
    }]);
    let findings = DetectInput {
        text: LONG_TURN,
        ..owner.detect_input()
    }
    .complete(matches.collect())
    .unwrap();
    let source = SourceContext::new(
        SourceContextParts {
            created_at: None,
            creator: Some(SourceIdentity::new("Dispatcher".into()).unwrap()),
            submitter: None,
            audience: Vec::new(),
            source: None,
            attachments: Vec::new(),
            lang: Some("en".into()),
            region: Some("CA".into()),
            segments: Vec::new(),
        },
        LONG_TURN,
    )
    .unwrap();
    let script = Arc::new(WindowProvider {
        predicate: owner.predicate(),
        source: json!(brain_protocol::ops::assertion_read::SourceContextView::from(&source)),
        prompts: Mutex::default(),
        overlap: tokio::sync::Barrier::new(2),
    });
    let resolver = FixedResolver::new(script.clone());
    let input = ComposeInput::new(
        LONG_TURN,
        Some(&source),
        &findings,
        owner.schema(),
        deadline(),
        ComposeStageLimits {
            max_document_bytes: 8192,
            candidates: COMPOSE_LIMITS,
        },
    )
    .unwrap();
    let composed = compose_windows(
        &LlmComposer::new(&resolver, "fixture", None),
        input,
        ComposeWindowLimits::new(36, 3, 2),
        Duration::from_secs(1),
        tokio::time::sleep,
    )
    .await
    .unwrap()
    .into_value();
    let mut starts = script
        .prompts
        .lock()
        .unwrap()
        .iter()
        .map(|prompt| prompt["window"]["start"].as_u64().unwrap() as usize)
        .collect::<Vec<_>>();
    starts.sort_unstable();
    assert_eq!(
        starts,
        [
            0,
            LONG_TURN.find("The weather").unwrap(),
            LONG_TURN.find("It supplies").unwrap()
        ]
    );
    let prepared = owner
        .prepare(1, SOURCE_REVISION, LONG_TURN, findings.value(), &composed)
        .unwrap();
    let derivation = owner.derivation(prepared);
    commit_space_derivation(
        owner.db.statement_write_txn().unwrap(),
        &derivation,
        &owner.keys,
        Lsn(3),
    )
    .unwrap();
    let txn = owner.db.read_txn().unwrap();
    let (_, rows) =
        SpaceAssertionTable::for_generation(owner.identity, owner.scope.namespace(), &owner.keys)
            .read(&txn, owner.memory, Some(SUBJECT), LONG_TURN)
            .unwrap()
            .unwrap();
    let [first, later] = rows.assertions() else {
        panic!("expected two unique admitted assertions");
    };
    for (row, text) in [(first, "Lúna supplies R7"), (later, "It supplies Q8")] {
        assert_eq!(row.span(), quote_in(LONG_TURN, text));
        assert_eq!(
            row.roles()[0].filler().value,
            first.roles()[0].filler().value
        );
        assert!(matches!(
            &row.roles()[0].filler().value,
            AssertionValue::Entity { .. }
        ));
    }
    let time = later.time().unwrap();
    assert_eq!(time.span(), Some(quote_in(LONG_TURN, "the next day")));
    assert_eq!(time.anchor().unwrap().target().ordinal(), first.id());
    assert_eq!(
        time.resolve(|_| Some(first.time().unwrap().resolve(|_| None))),
        AssertionTimeBounds::new(
            AssertionTimeBound::Known(day(11)),
            AssertionTimeBound::Known(day(12))
        )
        .unwrap()
    );
    let StageState::Completed(receipt) = rows.receipt().compose() else {
        panic!("expected successful composition with a window failure");
    };
    assert_eq!(
        receipt.window_failures(),
        &[ComposeWindowFailure {
            window: 1,
            span: quote_in(LONG_TURN, "The weather turned unexpectedly. "),
            reason: ComposeFailure::Deadline,
        }]
    );
}

#[test]
fn chunked_compose_preserves_the_one_window_request_and_output() {
    let owner = OwnerFixture::with_uploaded_schema();
    let findings = owner.detect_input().complete(owner.matches()).unwrap();
    let input = || {
        ComposeInput::new(
            TURN,
            None,
            &findings,
            owner.schema(),
            deadline(),
            ComposeStageLimits {
                max_document_bytes: 8192,
                candidates: COMPOSE_LIMITS,
            },
        )
        .unwrap()
    };
    let script = Arc::new(ProviderScript {
        response: json!({"candidates": [wire_relation(TURN, TURN, quote("supplies"), owner.predicate(), 1, 1)]}),
        predicate: owner.predicate(),
        calls: AtomicUsize::new(0),
    });
    let resolver = FixedResolver::new(script.clone());
    let composer = LlmComposer::new(&resolver, "fixture", None);
    let original = block_on(composer.compose(input())).unwrap();
    assert_eq!(script.calls.load(Ordering::Relaxed), 1);
    let windowed = block_on(compose_windows(
        &composer,
        input(),
        ComposeWindowLimits::new(36, 3, 2),
        Duration::from_secs(30),
        |_| std::future::pending(),
    ))
    .unwrap();
    assert_eq!(original, windowed);
    assert_eq!(script.calls.load(Ordering::Relaxed), 2);
}

#[test]
fn chunked_compose_preserves_failed_stage_when_every_window_fails() {
    use brain_core::nodes::assertion_derivation::DerivationReceipt;
    use brain_extractors::framework::assertion_stages::{StageFuture, StageOutput};
    use brain_storage::wal::payload::{
        decode_failed_derivation_receipt, encode_failed_derivation_receipt, AssertionSetCodecLimits,
    };

    struct Refuse;
    impl ComposePort for Refuse {
        fn compose<'a>(
            &'a self,
            _: ComposeInput<'a>,
        ) -> StageFuture<'a, Result<StageOutput<ComposedAssertions>, ComposeFailure>> {
            Box::pin(async { Err(ComposeFailure::Provider) })
        }
    }

    let owner = OwnerFixture::with_uploaded_schema();
    let findings = DetectInput {
        text: LONG_TURN,
        ..owner.detect_input()
    }
    .complete(owner.matches())
    .unwrap();
    let input = ComposeInput::new(
        LONG_TURN,
        None,
        &findings,
        owner.schema(),
        deadline(),
        ComposeStageLimits {
            max_document_bytes: 8192,
            candidates: COMPOSE_LIMITS,
        },
    )
    .unwrap();
    let (reason, failures) = block_on(compose_windows(
        &Refuse,
        input,
        ComposeWindowLimits::new(36, 3, 2),
        Duration::from_secs(30),
        |_| std::future::pending(),
    ))
    .unwrap_err()
    .into_parts();
    assert_eq!(reason, ComposeFailure::Provider);
    assert_eq!(
        failures
            .iter()
            .map(|row| (row.window, row.reason))
            .collect::<Vec<_>>(),
        [(0, reason), (1, reason), (2, reason)]
    );
    let detected = StageState::Completed(findings.into_value().into_findings());
    let failed =
        DerivationReceipt::new(detected, StageState::Failed(reason), StageState::NotRun).unwrap();
    let mut unordered = failures.clone();
    unordered.swap(0, 1);
    assert!(failed
        .clone()
        .with_failed_compose_windows(unordered)
        .is_err());
    let receipt = failed.with_failed_compose_windows(failures).unwrap();
    let limits = AssertionSetCodecLimits {
        max_assertions: 12,
        max_receipt_rows: 6,
        max_bytes: 2048,
    };
    let encoded = encode_failed_derivation_receipt(&receipt, limits).unwrap();
    assert_eq!(
        decode_failed_derivation_receipt(&encoded, limits).unwrap(),
        receipt
    );
    let too_few = AssertionSetCodecLimits {
        max_receipt_rows: 5,
        ..limits
    };
    assert!(encode_failed_derivation_receipt(&receipt, too_few).is_err());
    assert!(decode_failed_derivation_receipt(&encoded, too_few).is_err());
}
