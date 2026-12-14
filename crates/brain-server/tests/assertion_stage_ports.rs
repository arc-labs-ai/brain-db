#![cfg(target_os = "linux")]

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use brain_core::nodes::assertion::{
    AssertionLiteral, FactType, Modality, Polarity, Predicate, SlotCitation, SlotRole, SlotValue,
};
use brain_core::nodes::assertion_derivation::{
    AdmissionDisposition, AdmissionReason, AdmitReceiptRow, AssertionCandidate, AssertionSchema,
    AssertionSetRows, CandidateOutcome, CandidatePredicate, CandidateRole, CandidateSlot,
    CitationRef, ComposeDisposition, ComposeFailure, ComposeLimits, ComposeReason,
    ComposeReceiptRow, ComposeWindowFailure, ComposedAssertions, ComposedCandidate,
    DerivationAttemptContext, DerivationGeneration, DerivationKey, DetectFailure, DetectedMatch,
    DetectedSpans, DowngradeReason, ProposedTime, ProposedTimeUse, SlotDowngrade, SpanId,
    StageState, TimeRejectionPath,
};
use brain_core::nodes::source_context::{Locale, SourceContext, SourceIdentity};
use brain_core::time::{
    Alignment, AnchorFailure, Bound, CivilDateTime, Direction, EventTime, RelativeAnchor, Span,
    TimeAnchor, TimeExpression, TimeExtent, TimeInterval, TimePoint, TimePrecision, TimeUnit,
    UnknownTimeReason,
};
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
    max_roles: 24,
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
            self.scope.namespace(),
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
            assert!(instruction.contains(r#"entity finding must use {"span_id": ID}"#));
            assert!(instruction.contains("fill every grounded role, required or optional"));
            assert!(instruction.contains(r#"{"source_role":"speaker"}"#));
            assert!(instruction.contains(r#"{"source_role":"listener"}"#));
            assert!(instruction.contains("including possession and containment"));
            assert!(instruction.contains("Use habitual for a recurring"));
            assert!(instruction.contains("Encode context-relative quotes as relative"));
            assert!(instruction.contains("never as role values"));
            assert_eq!(
                predicate["description"],
                "Supply from a supplier to a component."
            );
            assert_eq!(predicate["aliases"], json!(["provides"]));
            let candidate = &contract["properties"]["candidates"]["items"]["properties"];
            assert!(candidate["modality"]["enum"]
                .as_array()
                .unwrap()
                .contains(&json!(Modality::Habitual)));
            assert!(candidate["predicate_id"]["anyOf"][0]["enum"]
                .as_array()
                .unwrap()
                .contains(&json!(self.predicate)));
            assert_eq!(serde_json::from_str::<Value>(schema).unwrap(), *contract);
            Ok(LlmResponse {
                content: self.response.to_string(),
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
    let relation = json!({
        "evidence": [{"span": quote("Lúna supplies R7")}],
        "reporter": null,
        "predicate_id": owner.predicate(),
        "predicate_surface": {"span": quote("supplies")},
        "fact_type": FactType::Relationship,
        "polarity": Polarity::Denied,
        "modality": Modality::Hypothetical,
        "roles": [
            {"role": 0, "value": {"span_id": 0}},
            {"role": 1, "value": {"span_id": 1}}
        ],
        "quantities": [],
        "times": []
    });
    let mut malformed = relation.clone();
    malformed["times"] = json!([{"relative": {
        "anchor": RelativeAnchor::SaidAt, "offset": -1, "unit": TimeUnit::Day,
        "align": Alignment::None, "direction": Direction::Past, "span": "point",
        "approximate": false, "use_as": "event", "quote": {"span_id": 2}
    }}]);
    let (composed, findings) = compose(&owner, vec![relation, malformed]);
    let receipt = composed.receipt_rows(&findings).unwrap();
    assert_eq!(receipt.used(), &[SpanId(0), SpanId(1)]);
    assert_eq!(receipt.unused(), &[SpanId(2)]);
    assert_eq!(
        receipt.outcomes(),
        &[
            ComposeReceiptRow {
                ordinal: 0,
                outcome: ComposeDisposition::Decoded
            },
            ComposeReceiptRow {
                ordinal: 1,
                outcome: ComposeDisposition::Rejected(ComposeReason::MalformedTimeAt(
                    TimeRejectionPath::for_proposal(0, "relative.offset")
                ))
            },
        ]
    );

    let CandidateOutcome::Decoded(candidate) = &composed.as_slice()[0].outcome else {
        panic!("expected grounded relationship");
    };
    assert_eq!(
        candidate.predicate(),
        CandidatePredicate::Declared {
            id: owner.predicate(),
            surface: quote("supplies")
        }
    );
    assert_eq!(candidate.fact_type(), FactType::Relationship);
    assert_eq!(candidate.polarity(), Polarity::Denied);
    assert_eq!(candidate.modality(), Modality::Hypothetical);
    assert_eq!(
        candidate.evidence()[0]
            .verify(&findings, TURN)
            .unwrap()
            .text(),
        "Lúna supplies R7"
    );
    let grounded: Vec<_> = candidate
        .roles()
        .iter()
        .map(|role| {
            (
                role.role,
                role.value
                    .citation()
                    .unwrap()
                    .verify(&findings, TURN)
                    .unwrap()
                    .text(),
            )
        })
        .collect();
    assert_eq!(
        grounded,
        [(SlotRole::new(0), "Lúna"), (SlotRole::new(1), "R7")]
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
fn compose_uses_entity_evidence_and_reserves_temporal_citations_for_time() {
    let owner = OwnerFixture::with_uploaded_schema();
    let relation = json!({
        "evidence": [{"span": quote("Lúna supplies R7")}],
        "reporter": null,
        "predicate_id": owner.predicate(),
        "predicate_surface": {"span": quote("supplies")},
        "fact_type": FactType::Relationship,
        "polarity": Polarity::Affirmed,
        "modality": Modality::Actual,
        "roles": [
            {"role": 0, "value": {"unresolved": {"citation": {"span": quote("Lúna")}}}},
            {"role": 1, "value": {"literal": {"citation": {"span_id": 1}, "value": "text"}}}
        ],
        "quantities": [],
        "times": [{"absolute": {
            "value": {"civil": {"year": 2040, "month": 3, "day": 10,
                "hour": 0, "minute": 0, "second": 0, "nanosecond": 0}},
            "precision": TimePrecision::Day,
            "use_as": "event",
            "quote": {"span_id": 2}
        }}]
    });
    let mut temporal_finding = relation.clone();
    temporal_finding["roles"][1]["value"] = json!({"span_id": 2});
    let mut temporal_literal = relation.clone();
    temporal_literal["roles"][1]["value"] = json!({
        "literal": {"citation": {"span": quote("2040-03-10")}, "value": "text"}
    });
    let (composed, findings) = compose(&owner, vec![relation, temporal_finding, temporal_literal]);
    let [first, second, third] = composed.as_slice() else {
        panic!("{composed:?}");
    };
    let CandidateOutcome::Decoded(grounded) = &first.outcome else {
        panic!("{first:?}");
    };
    assert_eq!(grounded.roles()[0].value, CandidateSlot::SpanId(SpanId(0)));
    assert_eq!(grounded.roles()[1].value, CandidateSlot::SpanId(SpanId(1)));
    assert_eq!(
        composed.receipt_rows(&findings).unwrap().used(),
        &[SpanId(0), SpanId(1), SpanId(2)]
    );
    for row in [second, third] {
        assert_eq!(
            row.outcome,
            CandidateOutcome::Rejected(ComposeReason::MalformedCitation)
        );
    }
}

fn candidate(
    ordinal: u32,
    predicate_id: PredicateId,
    evidence: CitationRef,
    roles: &[u32],
    times: Vec<ProposedTime>,
) -> ComposedCandidate {
    ComposedCandidate {
        ordinal,
        outcome: CandidateOutcome::Decoded(
            AssertionCandidate::new(
                vec![evidence],
                None,
                CandidatePredicate::Declared {
                    id: predicate_id,
                    surface: quote("supplies"),
                },
                FactType::Relationship,
                roles
                    .iter()
                    .enumerate()
                    .map(|(ordinal, &span_id)| CandidateRole {
                        role: SlotRole::new(ordinal.try_into().unwrap()),
                        value: CandidateSlot::SpanId(SpanId(span_id)),
                    })
                    .collect(),
                Vec::new(),
                Polarity::Denied,
                Modality::Hypothetical,
                times,
            )
            .unwrap(),
        ),
    }
}

fn day(day: u8) -> TimePoint {
    TimePoint::Civil(CivilDateTime::new(2040, 3, day, 0, 0, 0, 0).unwrap())
}

fn absolute() -> ProposedTime {
    ProposedTime::Expression {
        expression: TimeExpression::absolute(day(10), TimePrecision::Day, quote("2040-03-10")),
        use_as: ProposedTimeUse::Event,
        quote: CitationRef::Finding(SpanId(2)),
    }
}

fn relative(ordinal: u32) -> ProposedTime {
    ProposedTime::Expression {
        expression: TimeExpression::relative(
            RelativeAnchor::Assertion(ordinal),
            1,
            TimeUnit::Day,
            Alignment::None,
            Direction::Future,
            TimeExtent::Point,
            false,
            quote("2040-03-10"),
        )
        .unwrap(),
        use_as: ProposedTimeUse::Event,
        quote: CitationRef::Finding(SpanId(2)),
    }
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
            candidate(0, pred, evidence, &[0, 1], vec![relative(1)]),
            candidate(1, pred, evidence, &[0, 1], vec![absolute()]),
            candidate(2, undeclared, evidence, &[0, 1], vec![]),
            candidate(3, pred, evidence, &[0], vec![absolute()]),
            candidate(
                4,
                pred,
                CitationRef::Text(invalid_utf8_span()),
                &[0, 1],
                vec![],
            ),
            candidate(5, pred, evidence, &[0, 2], vec![]),
            candidate(6, pred, evidence, &[0, 1], vec![relative(99)]),
            candidate(7, pred, evidence, &[0, 1], vec![relative(8)]),
            candidate(8, pred, evidence, &[0, 1], vec![relative(7)]),
            ComposedCandidate {
                ordinal: 9,
                outcome: CandidateOutcome::Rejected(ComposeReason::MalformedTime),
            },
            candidate(10, pred, evidence, &[0, 1], vec![relative(3)]),
            candidate(11, pred, evidence, &[1, 0], vec![]),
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
    let admitted_id = |ordinal| AdmissionDisposition::Admitted(rows.key().assertion_id(ordinal));
    let drop_candidate = AdmissionDisposition::Dropped;
    let expected = [
        admitted_id(0),
        admitted_id(1),
        drop_candidate(AdmissionReason::InvalidReference),
        drop_candidate(AdmissionReason::InvalidRoleShape),
        drop_candidate(AdmissionReason::InvalidCitation),
        admitted_id(5),
        drop_candidate(AdmissionReason::InvalidReference),
        drop_candidate(AdmissionReason::CyclicReference),
        drop_candidate(AdmissionReason::CyclicReference),
        drop_candidate(AdmissionReason::ComposeRejected(
            ComposeReason::MalformedTime,
        )),
        admitted_id(10),
        drop_candidate(AdmissionReason::IncompatibleValue),
    ];
    assert_eq!(
        admitted.outcomes(),
        expected
            .into_iter()
            .enumerate()
            .map(|(ordinal, disposition)| {
                AdmitReceiptRow {
                    ordinal: ordinal.try_into().unwrap(),
                    disposition,
                }
            })
            .collect::<Vec<_>>()
    );
    assert_eq!(
        admitted.downgrades(),
        &[SlotDowngrade {
            ordinal: 5,
            role: SlotRole::new(1),
            reason: DowngradeReason::MissingEntityEvidence,
        }]
    );

    let [relative, absolute, downgraded, failed_anchor] = rows.assertions() else {
        panic!("assertions must preserve accepted ordinals");
    };
    assert_eq!(
        [
            relative.local_id(),
            absolute.local_id(),
            downgraded.local_id(),
            failed_anchor.local_id()
        ],
        [0, 1, 5, 10]
    );
    assert_eq!(
        relative.time().event_time(),
        &EventTime::Resolved {
            interval: TimeInterval::new(Bound::Closed(day(11)), Bound::Closed(day(12))).unwrap(),
            precision: TimePrecision::Day,
            approximate: false,
            quote: quote("2040-03-10"),
            anchor: TimeAnchor::RelativeTo(1),
        }
    );
    assert_eq!(
        failed_anchor.time().event_time(),
        &EventTime::Unknown(UnknownTimeReason::MissingAnchor(AnchorFailure::Absent))
    );
    assert_eq!(
        downgraded.predicate(),
        &Predicate::open("supplies", "supplies", quote("supplies")).unwrap()
    );
    assert_eq!(
        downgraded.slots().values()[1],
        (
            SlotRole::new(1),
            SlotValue::Literal {
                value: AssertionLiteral::Text,
                citation: SlotCitation::Span(quote("2040-03-10")),
            }
        )
    );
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
                0,
                owner.predicate(),
                CitationRef::Text(quote(TURN)),
                &[0, 1],
                vec![],
            ),
            candidate(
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
    let [(from_role, SlotValue::Entity { id: from, .. }), (to_role, SlotValue::Entity { id: to, .. })] =
        rows.assertions()[0].slots().values()
    else {
        panic!("expected two entity endpoints");
    };
    assert_eq!((*from_role, *to_role), (SlotRole::new(0), SlotRole::new(1)));
    assert_eq!((relation.from_entity, relation.to_entity), (*from, *to));
    assert_eq!(
        (relation.polarity, relation.modality),
        (Polarity::Denied, Modality::Hypothetical)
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
        &sealed,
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
                    json!({"absolute": {
                        "value": {"civil": CivilDateTime::new(2040, 3, 10, 0, 0, 0, 0).unwrap()},
                        "precision": TimePrecision::Day,
                        "use_as": "event",
                        "quote": {"span_id": 2}
                    }}),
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
                assert_eq!(prompt["window"]["times"][0]["quote"], "2040-03-10");
                (
                    "It supplies Q8",
                    3,
                    json!({"relative": {
                        "anchor": RelativeAnchor::Assertion(anchor.try_into().unwrap()),
                        "offset": 1,
                        "unit": TimeUnit::Day,
                        "align": Alignment::None,
                        "direction": Direction::Future,
                        "span": "point",
                        "approximate": false,
                        "use_as": "event",
                        "quote": {"span": quote_in(LONG_TURN, "the next day")}
                    }}),
                )
            };
            let predicate_start = if first {
                LONG_TURN.find("supplies").unwrap()
            } else {
                LONG_TURN.rfind("supplies").unwrap()
            } as u32;
            let row = json!({
                "evidence": [{"span": quote_in(LONG_TURN, evidence)}],
                "reporter": null,
                "predicate_id": self.predicate,
                "predicate_surface": {"span": Span::new(predicate_start, predicate_start + 8).unwrap()},
                "fact_type": FactType::Relationship,
                "polarity": Polarity::Affirmed,
                "modality": Modality::Actual,
                "roles": [
                    {"role": 0, "value": {"span_id": 0}},
                    {"role": 1, "value": {"span_id": object}}
                ],
                "quantities": [],
                "times": [time]
            });
            Ok(LlmResponse {
                content: json!({"candidates": [row.clone(), row]}).to_string(),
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
        None,
        Some(Locale::new("en-CA".into()).unwrap()),
        Some(SourceIdentity::new("Dispatcher".into()).unwrap()),
        None,
        None,
        Vec::new(),
    )
    .unwrap();
    let script = Arc::new(WindowProvider {
        predicate: owner.predicate(),
        source: json!(source),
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
        assert_eq!(row.fact_text().spans(), &[quote_in(LONG_TURN, text)]);
        assert_eq!(row.slots().values()[0].1, first.slots().values()[0].1);
        assert!(matches!(
            &row.slots().values()[0].1,
            SlotValue::Entity { .. }
        ));
    }
    assert_eq!(
        later.time().event_time(),
        &EventTime::Resolved {
            interval: TimeInterval::new(Bound::Closed(day(11)), Bound::Closed(day(12))).unwrap(),
            precision: TimePrecision::Day,
            approximate: false,
            quote: quote_in(LONG_TURN, "the next day"),
            anchor: TimeAnchor::RelativeTo(first.local_id()),
        }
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
        response: json!({"candidates": [{
            "evidence": [{"span": quote(TURN)}],
            "reporter": null,
            "predicate_id": owner.predicate(),
            "predicate_surface": {"span": quote("supplies")},
            "fact_type": FactType::Relationship,
            "polarity": Polarity::Affirmed,
            "modality": Modality::Actual,
            "roles": [
                {"role": 0, "value": {"span_id": 0}},
                {"role": 1, "value": {"span_id": 1}}
            ],
            "quantities": [],
            "times": []
        }]}),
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
