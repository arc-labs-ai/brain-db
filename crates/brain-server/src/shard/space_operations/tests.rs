use std::future::Future;
use std::num::{NonZeroU64, NonZeroUsize};
use std::time::Duration;

use brain_crypto::{FileReplica, GenerationBindingId};
use brain_metadata::select_active_space;
use brain_planner::executor::{ResidentSpaceRecords, ResidentSpaceUse};
use brain_workers::workers::{SpaceDerivationInput, SpaceDerivationTarget};

use brain_core::time::TimePrecision;
use brain_core::{MemoryKind, RequestId, Salience, SessionId};
use brain_metadata::{
    tables::memory::{MemoryMetadata, MemorySubject},
    MetadataDb, PlacementState, ReservePlacement, SpacePlacements, SpaceProvisionOutcome,
    SpacePublicationContinuation, StagedSpaceRegistration,
};
use brain_ops::write::{Write, WriteId};
use brain_ops::writer::{channel_wal_sink, WalAppendMessage};
use brain_protocol::envelope::response::TxnCommitResponse;
use brain_storage::wal::kinds::WalRecordKind;
use brain_storage::{NamespacePaths, ShardPaths, SpaceGenerationPaths, SpaceIdentity};

use super::super::{admit_and_spawn, dispatch_permit_channel, WalReplyDisposition};
use super::errors::selection_failure;
use super::*;

#[test]
fn recall_cancellation_signals_worker_on_drop() {
    let guard = RecallCancellation::new();
    let token = guard.token();
    let observed = std::sync::Barrier::new(2);
    let dropped = std::sync::Barrier::new(2);
    std::thread::scope(|scope| {
        let observed_by_worker = &observed;
        let dropped_by_owner = &dropped;
        let worker = scope.spawn(move || {
            let before = token.load(Ordering::Relaxed);
            observed_by_worker.wait();
            dropped_by_owner.wait();
            (before, token.load(Ordering::Relaxed))
        });
        observed.wait();
        drop(guard);
        dropped.wait();
        assert_eq!(worker.join().unwrap(), (false, true));
    });
}

#[test]
fn memories_similar_deadline_bounds_admission() {
    use brain_protocol::ops::query::{QueryRequest, RetrieverSelectionWire};
    use brain_protocol::{MemorySimilarRequest, QueryExplainRequest};

    let fixture = Fixture::new();
    run_on_shard(move || async move {
        let (writer, drain) = fixture.owner();
        let caller = fixture.caller(fixture.first, None);
        for slot in 1..=10 {
            let request = RequestId::from([slot as u8; 16]);
            let intent = fixture.intent(fixture.first, &caller, slot, request, 11);
            let write = glommio::spawn_local(writer.clone().persist_encode(caller.clone(), intent));
            deliver(drain.recv_async().await.unwrap(), &writer, Lsn(slot));
            write.await.unwrap();
        }
        let watermark = writer.watermark.clone();
        writer.close().await;

        let machine = brain_core::bounds::MachineBounds {
            space_records_cache_share_bytes: 0,
            ..*brain_core::bounds::active()
        };
        let bounds = RegistryBounds::for_shard(&machine, machine.requests_per_shard);
        assert_eq!(bounds.max_resident().get(), 2);
        let (wal, _drain) = channel_wal_sink();
        let owner = Arc::new(
            SpaceOperations::build(
                fixture.stores.clone(),
                Some(Arc::clone(&fixture.keys)),
                wal,
                watermark,
                bounds,
                None,
                Default::default(),
                None,
                None,
            )
            .unwrap(),
        );
        let sibling = owner
            .subscription_read(&fixture.caller(fixture.sibling, None))
            .await
            .unwrap();
        let knowledge = owner
            .subscription_read(&fixture.caller(fixture.knowledge, None))
            .await
            .unwrap();
        let key = SlotKey::new(fixture.namespace, fixture.first.space()).unwrap();
        assert!(owner.registry.resident(key).is_none());

        let request = MemorySimilarRequest {
            memory_id: fixture.memory(1).raw(),
            limit: Some(5),
            min_score: None,
            same_speaker: false,
            act_as: None,
        };
        let explain = QueryExplainRequest {
            query: QueryRequest {
                text: TEXT.into(),
                entity_anchor: None,
                kind_filter: vec![],
                predicate_filter: vec![],
                session_filter: None,
                time_filter: None,
                as_of_record_time_unix_nanos: None,
                confidence_min: None,
                include_tombstoned: false,
                include_superseded: false,
                limit: 5,
                retrievers: RetrieverSelectionWire::Auto,
                fusion_config: None,
            },
            act_as: None,
        };
        let within = Duration::from_millis(150);
        let explain_error = owner
            .clone()
            .explain(
                caller.clone(),
                explain,
                Default::default(),
                Instant::now() + within,
            )
            .await
            .unwrap_err();
        let similar_error = glommio::timer::timeout(Duration::from_secs(1), async {
            Ok(owner
                .clone()
                .memory_similar(caller.clone(), request.clone(), Instant::now() + within)
                .await)
        })
        .await
        .expect("similarity must return before the registry wait limit")
        .unwrap_err();
        for error in [explain_error, similar_error] {
            assert!(
                matches!(
                    error,
                    OpError::RecallInterrupted(
                        brain_planner::executor::QueryInterrupted::Deadline(_)
                    )
                ),
                "{error:?}"
            );
        }
        drop((sibling, knowledge));

        let response = owner
            .clone()
            .memory_similar(caller, request, Instant::now() + Duration::from_secs(3))
            .await
            .unwrap();
        assert_eq!(response.items.len(), 5);
        assert!(!response.incomplete);
        owner.close().await;
    });
}

const CACHE: NonZeroUsize = NonZeroUsize::new(4 * 1024 * 1024).unwrap();
const LIMIT: NonZeroU64 = NonZeroU64::new(2).unwrap();
const NAMESPACE: &str = "resident_fixture";
const FOREIGN_NAMESPACE: &str = "foreign-fixture";
/// Namespace stores and spaces a [`Fixture`] creates.
const FIXTURE_NAMESPACES: usize = 2;
const FIXTURE_SPACES: u64 = 3;
const TEXT: &str = "Exact generation retained this café memory. Acme Corporation end Springfield. Acme Corporation end Shelbyville. Priya Nair affect Google.";
const VECTOR: [f32; brain_core::VECTOR_DIM] = [0.25; brain_core::VECTOR_DIM];

fn source_context_at(nanos: i128) -> brain_protocol::ops::assertion_read::SourceContextView {
    use brain_core::nodes::{CreatedAt, SourceContext, SourceContextParts};
    let context = SourceContext::new(
        SourceContextParts {
            created_at: Some(
                CreatedAt::new(
                    brain_core::time::TimePoint::Instant(nanos),
                    TimePrecision::Nanos,
                    None,
                )
                .unwrap(),
            ),
            creator: None,
            submitter: None,
            audience: Vec::new(),
            source: None,
            attachments: Vec::new(),
            lang: None,
            region: None,
            segments: Vec::new(),
        },
        "",
    )
    .unwrap();
    (&context).into()
}

struct Fixture {
    _root: tempfile::TempDir,
    stores: NamespaceStores,
    keys: Arc<KeystoreKeySources>,
    namespace: NamespaceId,
    foreign_namespace: NamespaceId,
    paths: NamespacePaths,
    first: SpaceIdentity,
    sibling: SpaceIdentity,
    knowledge: SpaceIdentity,
}

impl Fixture {
    fn new() -> Self {
        Self::opened(None)
    }

    /// A fixture whose shard metadata runs `maintainers` on every statement
    /// write of its spaces.
    fn opened(maintainers: Option<Arc<brain_metadata::StatementMaintainers>>) -> Self {
        let root = tempfile::tempdir().unwrap();
        let shard_root = root.path().join("0");
        brain_storage::ensure_dirs(&shard_root).unwrap();
        let config = crate::config::KeystoreConfig {
            dir: Some(root.path().join("keys")),
            replica_dir: Some(root.path().join("replica")),
            signing_seed: None,
        };
        let keys = Arc::new(super::super::keys::open(&config, root.path(), None).unwrap());
        let layout = ShardPaths::at(&shard_root);
        let shared = MetadataDb::open(layout.metadata_db()).unwrap();
        let shared = Arc::new(match maintainers {
            Some(maintainers) => shared.with_statement_maintainers(maintainers),
            None => shared,
        });
        let txn = shared.write_txn().unwrap();
        let namespace =
            brain_metadata::namespace::namespace_intern_or_get(&txn, NAMESPACE, 1).unwrap();
        let foreign_namespace =
            brain_metadata::namespace::namespace_intern_or_get(&txn, FOREIGN_NAMESPACE, 1).unwrap();
        txn.commit().unwrap();
        let stores = NamespaceStores::try_new(shared, &shard_root).unwrap();
        let paths = stores.catalog().lookup(namespace).unwrap();
        std::fs::create_dir_all(paths.root()).unwrap();
        let control = stores.get(namespace).unwrap();
        SpacePlacements::new(control.db(), paths.uuid(), LIMIT)
            .unwrap()
            .initialize()
            .unwrap();
        let (_, mut keystore, ring) = keys
            .initialize_generation_custody(&paths)
            .unwrap()
            .into_parts();
        let mut publish = SpacePublicationContinuation::new(
            &control,
            stores.catalog(),
            namespace,
            &mut keystore,
            &ring,
            CACHE,
            LIMIT,
        )
        .unwrap();
        let mut publish_space = |number: u8, space: SpaceId| {
            let registration = StagedSpaceRegistration::new(
                paths.uuid(),
                space,
                [number; 16],
                10,
                format!("space-{number}"),
                None,
            )
            .unwrap();
            let SpaceProvisionOutcome::Published(receipt) =
                publish.provision_first(registration).unwrap()
            else {
                panic!("fresh fixture must publish a generation");
            };
            receipt.identity()
        };
        let first = publish_space(5, SpaceId::from([5; 16]));
        let sibling = publish_space(6, SpaceId::from([6; 16]));
        let knowledge = publish_space(
            7,
            SpaceId::from(brain_metadata::knowledge_space(namespace.raw())),
        );
        let fixture = Self {
            _root: root,
            stores,
            keys,
            namespace,
            foreign_namespace,
            paths,
            first,
            sibling,
            knowledge,
        };
        fixture.calibrate(fixture.first);
        fixture.calibrate(fixture.sibling);
        fixture
    }

    /// Stores memory-text and entity-name calibrations of the fixture's
    /// embedding models (memories under `[1; 16]`, entity vectors under
    /// `[0x3C; 16]`) in `identity`, measured over many arbitrary pairs all at
    /// cosine one half, so the fixture's equal vectors are related and the
    /// few pairs a test's records add almost never move the bar.
    fn calibrate(&self, identity: SpaceIdentity) {
        use brain_core::similarity_calibration::{pair_draw, SimilarityPopulation, SAMPLE};
        let samples: Vec<_> = (0..(SAMPLE * 1024) as u32)
            .map(|index| brain_metadata::PairSample::new(0.5, pair_draw([1; 16], [2; 16], index)))
            .collect();
        let db = MetadataDb::open(self.frame_paths(identity).records()).unwrap();
        let txn = db.write_txn().unwrap();
        for (model, population) in [
            ([1; 16], SimilarityPopulation::MemoryText),
            ([0x3C; 16], SimilarityPopulation::EntityName),
        ] {
            brain_metadata::observe_calibration(&txn, model, population, &samples).unwrap();
        }
        txn.commit().unwrap();
    }

    /// A fixture whose first space declares the fixture entity types.
    fn with_fixture_vocabulary() -> Self {
        let mut source = format!("namespace {NAMESPACE}\n");
        for name in brain_metadata::test_support::FIXTURE_ENTITY_TYPES {
            source.push_str(&format!("define entity_type {name} {{}}\n"));
        }
        Self::with_space_schema(&source)
    }

    fn with_assertion_schema() -> Self {
        Self::new().committing_schema(&Self::assertion_schema())
    }

    /// The assertion fixture whose statement writes queue statement-vector
    /// work, as a shard serving statement vectors does.
    fn with_statement_vector_assertions() -> Self {
        Self::opened(Some(Arc::new(brain_metadata::StatementMaintainers::new(
            vec![Arc::new(brain_metadata::StatementVectorMaintainer)],
            Vec::new(),
            8,
        ))))
        .committing_schema(&Self::assertion_schema())
    }

    fn assertion_schema() -> String {
        format!(
            r#"namespace {NAMESPACE}
define entity_type Concept {{}}
define entity_type Person {{}}
define label_group fixture_subjects {{
    kind: Entity
    labels: [
        fixture_organization: "named organization" -> Concept,
        fixture_person: "named person" -> Person
    ]
}}
define predicate end {{
    kind: Event
    subject: Entity<Concept>
    object: Value<text>
}}
define predicate affect {{
    kind: Fact
    subject: Entity<Person>
    object: Value<text>
}}
"#
        )
    }

    /// A fixture whose first space commits `source` as its schema version 1.
    fn with_space_schema(source: &str) -> Self {
        Self::new().committing_schema(source)
    }

    /// This fixture with its first space committing `source` as its schema
    /// version 1.
    fn committing_schema(self, source: &str) -> Self {
        use brain_metadata::space_schema::{
            commit_space_schema, SpaceSchemaDecls, SpaceSchemaMode, SpaceSchemaOrigin,
            SpaceSchemaOutcome, SpaceSchemaRequest,
        };
        use brain_protocol::schema::{parse_schema, validator::validate_composed};

        let fixture = self;
        let system = brain_metadata::system_schema::system_declarations().unwrap();
        let overlay = parse_schema(source).unwrap();
        let declarations = SpaceSchemaDecls::from_schema(
            validate_composed(&overlay, system.schema().as_schema()).unwrap(),
        )
        .unwrap();
        let request = SpaceSchemaRequest::new(
            SpaceSchemaOrigin {
                identity: fixture.first,
                namespace: fixture.namespace,
                request_id: RequestId::from([0xA1; 16]),
                request_digest: *blake3::hash(source.as_bytes()).as_bytes(),
                at_unix_nanos: 10,
            },
            SpaceSchemaMode::Merge(declarations),
            1,
        )
        .unwrap();
        let db = MetadataDb::open(fixture.frame_paths(fixture.first).records()).unwrap();
        let outcome =
            commit_space_schema(db.statement_write_txn().unwrap(), &request, Lsn(1)).unwrap();
        assert!(matches!(
            outcome,
            SpaceSchemaOutcome::Applied { version: 1 }
        ));
        fixture
    }

    fn owner(&self) -> (Arc<SpaceOperations>, flume::Receiver<WalAppendMessage>) {
        let (wal, drain) = channel_wal_sink();
        let owner = Arc::new(
            SpaceOperations::new(
                self.stores.clone(),
                Some(Arc::clone(&self.keys)),
                wal,
                RedbCommittedWatermark::new(),
            )
            .unwrap(),
        );
        (owner, drain)
    }

    fn first_party_caller(&self, identity: SpaceIdentity) -> RequestCaller {
        RequestCaller::from_scope(
            identity.space(),
            [7; 16],
            [8; 16],
            NAMESPACE.into(),
            brain_metadata::api_keys::bits::ENCODE | brain_metadata::api_keys::bits::RECALL,
        )
    }

    fn caller(&self, identity: SpaceIdentity, subject: Option<SubjectId>) -> RequestCaller {
        self.first_party_caller(identity).delegated(subject)
    }

    fn memory(&self, slot: u64) -> MemoryId {
        MemoryId::pack(self.namespace.raw(), slot, 1)
    }

    fn intent(
        &self,
        identity: SpaceIdentity,
        caller: &RequestCaller,
        slot: u64,
        request: RequestId,
        digest: u8,
    ) -> SpaceEncodeIntent {
        self.intent_with_content_hash(identity, caller, slot, request, digest, None)
    }

    fn intent_with_content_hash(
        &self,
        identity: SpaceIdentity,
        caller: &RequestCaller,
        slot: u64,
        request: RequestId,
        digest: u8,
        content_hash: Option<[u8; 32]>,
    ) -> SpaceEncodeIntent {
        self.intent_for_phase(
            identity,
            request,
            digest,
            self.memory_phase(identity, caller, slot, TEXT, content_hash),
        )
    }

    fn intent_for_phase(
        &self,
        identity: SpaceIdentity,
        request: RequestId,
        digest: u8,
        phase: Phase,
    ) -> SpaceEncodeIntent {
        let write = Write::single(
            WriteId::from_request(request, identity.space()),
            identity.space(),
            phase,
        )
        .with_namespace(self.namespace)
        .with_request_hash([digest; 32]);
        SpaceEncodeIntent::new(identity, self.stores.catalog(), request, write).unwrap()
    }

    fn memory_phase(
        &self,
        identity: SpaceIdentity,
        caller: &RequestCaller,
        slot: u64,
        text: &str,
        content_hash: Option<[u8; 32]>,
    ) -> Phase {
        Phase::UpsertMemory {
            source_context: None,
            id: self.memory(slot),
            text: text.into(),
            vector: Some(Box::new(VECTOR)),
            kind: MemoryKind::Episodic,
            salience: Salience::default(),
            session_id: SessionId::NONE,
            subject: MemorySubject::for_scope(
                self.namespace,
                identity.space(),
                caller.mention_subject(),
            )
            .unwrap(),
            tier: caller.trust_tier(),
            ingested_at: 100,
            arena_slot: slot,
            embedding_model_fp: [1; 16],
            content_hash,
            deduplicate: content_hash.is_some(),
        }
    }

    fn frame_paths(&self, identity: SpaceIdentity) -> SpaceGenerationPaths {
        SpaceGenerationPaths::new(self.stores.catalog().shard_root(), &self.paths, identity)
            .unwrap()
    }

    /// Read `identity`'s committed generation as a cold open finds it on disk:
    /// the active placement, its published records and the namespace keystore.
    /// Every owner that held the generation is closed first.
    fn stored<T>(
        &self,
        identity: SpaceIdentity,
        read: impl FnOnce(
            &ResidentSpaceUse,
            &GenerationRootKeys<'_, Arc<FileReplica>>,
            GenerationBindingId,
        ) -> T,
    ) -> T {
        let control = self.stores.get(self.namespace).unwrap();
        let (_, mut keystore, ring) = self
            .keys
            .open_generation_custody_existing(&self.paths)
            .unwrap()
            .into_parts();
        let selected = select_active_space(
            &control,
            self.stores.catalog(),
            self.namespace,
            identity.space(),
            &mut keystore,
            &ring,
            NonZeroU64::MIN,
        )
        .unwrap();
        let PlacementState::Active(evidence) = selected.placement().state() else {
            panic!("a published space has an active placement");
        };
        let binding = GenerationBindingId::from_bytes(evidence.key_binding()).unwrap();
        let resident = ResidentSpaceRecords::open(
            selected.pin().unwrap(),
            self.namespace,
            self.stores.catalog(),
            CACHE,
        )
        .unwrap();
        assert_eq!(resident.identity(), identity);
        let operation = resident.try_write(identity).unwrap();
        let keys = GenerationRootKeys::new(identity, &mut keystore, &ring).unwrap();
        read(operation.resident(), &keys, binding)
    }
}

#[derive(Clone, Copy)]
struct AssertionFixture<'a> {
    referent: &'a str,
    label: &'static str,
    predicate: &'static str,
    object: &'static str,
    kind: brain_core::nodes::AssertionKind,
}

impl<'a> AssertionFixture<'a> {
    /// An organization fact over surfaces of the fixture text that share no
    /// word with the fact of any other slot, so the facts of different slots
    /// read and write no common entry.
    fn unrelated(slot: u64) -> Self {
        const NAMES: [(&str, &str); 4] = [
            ("Acme Corporation", "Springfield"),
            ("Priya Nair", "Google"),
            ("café", "memory"),
            ("Exact", "Shelbyville"),
        ];
        let (referent, object) = NAMES[usize::try_from(slot).unwrap() % NAMES.len()];
        Self {
            referent,
            object,
            ..Self::ORGANIZATION
        }
    }

    const ORGANIZATION: Self = Self {
        referent: "Acme Corporation",
        label: "fixture_organization",
        predicate: "end",
        object: "Springfield",
        kind: brain_core::nodes::AssertionKind::Event,
    };

    const PERSON: Self = Self {
        referent: "Priya Nair",
        label: "fixture_person",
        predicate: "affect",
        object: "Google",
        kind: brain_core::nodes::AssertionKind::State,
    };

    async fn load(
        self,
        owner: &Arc<SpaceOperations>,
        target: SpaceDerivationTarget,
        memory: MemoryId,
    ) -> brain_workers::workers::SpaceDerivationMember {
        let mut inputs = owner
            .clone()
            .derivation_tracked_inputs(target, vec![memory])
            .await
            .unwrap();
        let input = inputs.pop().expect("fixture memory is queued");
        assert!(inputs.is_empty());
        self.member(&input)
    }

    fn member(self, input: &SpaceDerivationInput) -> brain_workers::workers::SpaceDerivationMember {
        self.classified_member(input, None)
    }

    fn classified_member(
        self,
        input: &SpaceDerivationInput,
        class: Option<&str>,
    ) -> brain_workers::workers::SpaceDerivationMember {
        use brain_core::nodes::assertion_derivation::{
            AssertionCandidate, CandidateOutcome, CandidatePredicate, CandidateRole, CandidateSlot,
            CitationRef, ComposeLimits, ComposedCandidate, DetectedMatch, SpanId,
        };
        use brain_core::nodes::assertion_derivation::{
            AssertionCandidateParts, CandidateCitation, CandidateEntity, CandidateEntityRef,
        };
        use brain_core::nodes::{
            AssertionPredicate, Modality, Polarity, PredicateResolution, Recurrence, StructuralSlot,
        };
        use brain_core::time::Span;
        use brain_extractors::framework::assertion_stages::{
            ComposeInput, ComposeStageLimits, DetectInput, DetectLimits,
        };

        let input = input.active().expect("fixture memory is live");
        let attempt = input.attempt();
        let schema = attempt.schema();
        let text = input.text();
        let quote = |needle: &str| {
            let start = text
                .find(needle)
                .expect("fixture contains the quoted surface");
            Span::new(start as u32, (start + needle.len()) as u32).unwrap()
        };
        let label = schema
            .detection_labels()
            .groups()
            .iter()
            .flat_map(|group| &group.labels)
            .find(|label| label.key.as_ref() == self.label)
            .expect("fixture label is declared")
            .id;
        let predicate = schema
            .predicates()
            .iter()
            .find(|predicate| {
                predicate
                    .key
                    .rsplit_once(':')
                    .is_some_and(|(_, name)| name == self.predicate)
            })
            .expect("fixture predicate is declared")
            .id;
        let deadline = Instant::now() + Duration::from_secs(3);
        let findings = DetectInput {
            memory_id: input.memory_id(),
            text,
            schema,
            deadline,
            limits: DetectLimits {
                max_group_windows: 16,
                max_findings: 16,
            },
        }
        .complete(vec![DetectedMatch {
            label,
            span: quote(self.referent),
            score: 0.9,
        }])
        .unwrap();
        let object = CitationRef::Text(quote(self.object));
        let surface = quote(self.predicate);
        let mut candidate = AssertionCandidate::new(AssertionCandidateParts {
            id: 1,
            text: text.as_ref().into(),
            span: CitationRef::Text(Span::new(0, text.len() as u32).unwrap()),
            predicate: Some(CandidatePredicate {
                sense: AssertionPredicate::new(
                    self.predicate.into(),
                    "describes the cited proposition".into(),
                    Some(self.predicate.into()),
                    Some(surface),
                    "en".into(),
                    PredicateResolution::Declared(predicate),
                    text,
                )
                .unwrap(),
                citation: Some(CitationRef::Text(surface)),
            }),
            kind: self.kind,
            roles: vec![
                CandidateRole::Slot {
                    slot: StructuralSlot::Subject,
                    value: CandidateSlot::Entity(CandidateEntity::new(
                        CandidateEntityRef::Finding(SpanId(0)),
                        None,
                        false,
                    )),
                },
                CandidateRole::Slot {
                    slot: StructuralSlot::Object,
                    value: CandidateSlot::Literal {
                        text: self.object.into(),
                        citation: CandidateCitation::Quote(object),
                    },
                },
            ],
            circumstances: Vec::new(),
            polarity: Polarity::Positive,
            modality: Modality::Actual,
            recurrence: Recurrence::Single,
            property: None,
            attribution: Vec::new(),
            links: Vec::new(),
            nested: false,
            schema_generation: schema.schema_generation_id(),
        })
        .unwrap();
        if let Some(class) = class {
            candidate
                .classify(
                    quote(self.referent),
                    brain_core::nodes::assertion_derivation::EntityClass::new(class).unwrap(),
                )
                .unwrap();
        }
        let composed = ComposeInput::new(
            text,
            brain_extractors::framework::assertion_stages::MemoryOrigin::of_attempt(attempt),
            &findings,
            schema,
            deadline,
            ComposeStageLimits {
                max_document_bytes: 1024,
                candidates: ComposeLimits {
                    max_candidates: 4,
                    max_roles: 8,
                },
            },
        )
        .unwrap()
        .complete(
            0,
            vec![ComposedCandidate {
                ordinal: 0,
                outcome: CandidateOutcome::Decoded(candidate),
            }],
        )
        .unwrap();
        brain_workers::workers::SpaceDerivationMember::new(input, findings, composed).unwrap()
    }
}

/// The queued derivation input of one memory.
async fn queued_input(
    owner: &Arc<SpaceOperations>,
    target: SpaceDerivationTarget,
    memory: MemoryId,
) -> SpaceDerivationInput {
    let mut inputs = owner
        .clone()
        .derivation_tracked_inputs(target, vec![memory])
        .await
        .unwrap();
    let input = inputs.pop().expect("memory is queued for derivation");
    assert!(inputs.is_empty());
    input
}

/// A derivation whose compose stage failed at the provider.
fn failed_member(input: &SpaceDerivationInput) -> brain_workers::workers::SpaceDerivationMember {
    use brain_core::nodes::assertion_derivation::{ComposeFailure, DerivationReceipt, StageState};

    brain_workers::workers::SpaceDerivationMember::failed(
        input.active().expect("memory is live"),
        DerivationReceipt::new(
            StageState::NotRun,
            StageState::Failed(ComposeFailure::ProviderRefused),
            StageState::NotRun,
        )
        .unwrap(),
    )
    .unwrap()
}

/// A completed derivation that found and composed nothing.
fn empty_member(input: &SpaceDerivationInput) -> brain_workers::workers::SpaceDerivationMember {
    use brain_extractors::framework::assertion_stages::{
        ComposeInput, ComposeStageLimits, DetectInput, DetectLimits,
    };

    let input = input.active().expect("memory is live");
    let attempt = input.attempt();
    let schema = attempt.schema();
    let text = input.text();
    let deadline = Instant::now() + Duration::from_secs(3);
    let findings = DetectInput {
        memory_id: input.memory_id(),
        text,
        schema,
        deadline,
        limits: DetectLimits {
            max_group_windows: 16,
            max_findings: 16,
        },
    }
    .complete(Vec::new())
    .unwrap();
    let composed = ComposeInput::new(
        text,
        brain_extractors::framework::assertion_stages::MemoryOrigin::of_attempt(attempt),
        &findings,
        schema,
        deadline,
        ComposeStageLimits {
            max_document_bytes: 1024,
            candidates: brain_core::nodes::assertion_derivation::ComposeLimits {
                max_candidates: 4,
                max_roles: 8,
            },
        },
    )
    .unwrap()
    .complete(0, Vec::new())
    .unwrap();
    brain_workers::workers::SpaceDerivationMember::new(input, findings, composed).unwrap()
}

pub fn published_encode_fixture() -> (tempfile::TempDir, Arc<KeystoreKeySources>, RequestCaller) {
    let fixture = Fixture::new();
    let caller = fixture.caller(fixture.first, None);
    let Fixture { _root, keys, .. } = fixture;
    (_root, keys, caller)
}

#[tokio::test(flavor = "current_thread")]
async fn native_space_create_dispatch_publishes_distinct_sibling_generations() {
    use super::super::{DispatchError, ShardSpawnConfig};
    use brain_ops::DispatchOutcome;
    use brain_protocol::{RequestBody, ResponseBody, SpaceCreateRequest};

    let fixture = Fixture::new();
    let Fixture {
        _root: root,
        stores,
        keys,
        namespace,
        paths,
        first,
        sibling,
        ..
    } = fixture;
    let control = stores.get(namespace).unwrap();
    drop(control);
    drop(stores);

    let embedder = Arc::new(NativeFixtureEmbedder::default());
    let mut config = ShardSpawnConfig::new(root.path(), embedder)
        .with_fixture_key_sources()
        .with_generation_custody(Some(keys));
    config.rerank.enabled = false;
    let (handle, joiner) = spawn_fixture_shard(config).unwrap();
    let create = |space: SpaceId, label: &'static str, request_id: [u8; 16]| {
        let handle = handle.clone();
        let caller = RequestCaller::from_scope(
            space,
            [7; 16],
            [8; 16],
            NAMESPACE.into(),
            brain_metadata::api_keys::bits::ENCODE,
        );
        async move {
            handle
                .dispatch_op(
                    RequestBody::SpaceCreate(SpaceCreateRequest {
                        metadata: None,
                        act_as: None,
                        extraction: brain_protocol::ExtractionMode::Enabled,
                    }),
                    caller
                        .with_space_string(label.into())
                        .with_operation_key(request_id),
                    tracing::Span::none(),
                )
                .await
        }
    };

    let first_new = SpaceId::from([44; 16]);
    let second_new = SpaceId::from([45; 16]);
    let denied_space = SpaceId::from([43; 16]);
    let denied_caller = RequestCaller::from_scope(
        denied_space,
        [7; 16],
        [8; 16],
        NAMESPACE.into(),
        brain_metadata::api_keys::bits::RECALL,
    )
    .with_space_string("native-create-denied".into());
    assert!(matches!(
        handle
            .dispatch_op(
                RequestBody::SpaceCreate(SpaceCreateRequest {
                    metadata: None,
                    act_as: None,
                    extraction: brain_protocol::ExtractionMode::Enabled,
                }),
                denied_caller,
                tracing::Span::none(),
            )
            .await,
        Err(DispatchError::Op(OpError::Unauthorized(_)))
    ));

    let first_response = create(first_new, "native-create-a", [44; 16])
        .await
        .unwrap();
    let replay = create(first_new, "native-create-a", [44; 16])
        .await
        .unwrap();
    let existing = create(first_new, "native-create-a", [46; 16])
        .await
        .unwrap();
    let second_response = create(second_new, "native-create-b", [45; 16])
        .await
        .unwrap();
    let response = |outcome: DispatchOutcome| match outcome {
        DispatchOutcome::Single(body) => match body {
            ResponseBody::SpaceCreate(response) => response,
            other => panic!("SPACE_CREATE returned {other:?}"),
        },
        DispatchOutcome::Stream(_) => panic!("SPACE_CREATE must return one frame"),
    };
    let first_response = response(first_response);
    let replay = response(replay);
    let existing = response(existing);
    let second_response = response(second_response);
    assert!(first_response.created);
    // A retry of the creating request answers what the original answered; a
    // different request for the same space finds it existing.
    assert_eq!(replay, first_response);
    assert!(!existing.created);
    assert_eq!(
        existing.created_at_unix_nanos,
        first_response.created_at_unix_nanos
    );
    assert!(second_response.created);
    assert_eq!(first_response.space, "native-create-a");
    assert_eq!(second_response.space, "native-create-b");

    drop(handle);
    tokio::task::spawn_blocking(move || joiner.join())
        .await
        .unwrap()
        .unwrap();

    let control = brain_metadata::MetadataDb::open(paths.metadata_db()).unwrap();
    let placements = SpacePlacements::new(control.db(), paths.uuid(), LIMIT).unwrap();
    let first_placement = placements.lookup(first_new).unwrap().unwrap();
    let second_placement = placements.lookup(second_new).unwrap().unwrap();
    let old_first = placements.lookup(first.space()).unwrap().unwrap();
    let old_sibling = placements.lookup(sibling.space()).unwrap().unwrap();
    assert_ne!(
        first_placement.intent().identity(),
        second_placement.intent().identity()
    );
    assert_eq!(first_placement.intent().identity().space(), first_new);
    assert_eq!(second_placement.intent().identity().space(), second_new);
    assert!(placements.lookup(denied_space).unwrap().is_none());
    assert_eq!(
        first_placement.intent().identity().namespace(),
        paths.uuid()
    );
    assert_eq!(
        second_placement.intent().identity().namespace(),
        paths.uuid()
    );
    assert_eq!(old_first.intent().identity(), first);
    assert_eq!(old_sibling.intent().identity(), sibling);
}

#[tokio::test(flavor = "current_thread")]
async fn native_space_create_refuses_missing_or_damaged_custody() {
    use std::os::unix::fs::MetadataExt;

    use super::super::{DispatchError, ShardSpawnConfig};
    use brain_protocol::{RequestBody, SpaceCreateRequest};

    for missing in [false, true] {
        let Fixture {
            _root: root,
            stores,
            keys,
            paths,
            ..
        } = Fixture::new();
        drop(stores);
        let custody_path = paths.spaces_keystore();
        let retained = root.path().join("retained-generation-custody");
        std::fs::rename(&custody_path, &retained).unwrap();
        let before = if missing {
            None
        } else {
            std::fs::write(&custody_path, [0_u8]).unwrap();
            Some(std::fs::metadata(&custody_path).unwrap())
        };

        let embedder = Arc::new(NativeFixtureEmbedder::default());
        let mut config = ShardSpawnConfig::new(root.path(), embedder)
            .with_fixture_key_sources()
            .with_generation_custody(Some(keys));
        config.rerank.enabled = false;
        let (handle, joiner) = spawn_fixture_shard(config).unwrap();
        let space = SpaceId::from([46; 16]);
        let caller = RequestCaller::from_scope(
            space,
            [7; 16],
            [8; 16],
            NAMESPACE.into(),
            brain_metadata::api_keys::bits::ENCODE,
        )
        .with_space_string("native-create-damaged".into());
        assert!(matches!(
            handle
                .dispatch_op(
                    RequestBody::SpaceCreate(SpaceCreateRequest {
                        metadata: None,
                        act_as: None,
                        extraction: brain_protocol::ExtractionMode::Enabled,
                    }),
                    caller,
                    tracing::Span::none(),
                )
                .await,
            Err(DispatchError::Op(OpError::NamespaceStorageUnavailable { detail }))
                if detail.contains("keystore.unopenable")
                    && (!missing || detail.contains("existing generation custody state is missing"))
        ));
        drop(handle);
        tokio::task::spawn_blocking(move || joiner.join())
            .await
            .unwrap()
            .unwrap();

        if let Some(before) = before {
            let after = std::fs::metadata(&custody_path).unwrap();
            assert_eq!(after.ino(), before.ino());
            assert_eq!(after.len(), before.len());
            assert_eq!(after.modified().unwrap(), before.modified().unwrap());
        } else {
            assert_eq!(
                std::fs::symlink_metadata(&custody_path).unwrap_err().kind(),
                std::io::ErrorKind::NotFound
            );
        }

        let control = MetadataDb::open(paths.metadata_db()).unwrap();
        let placements = SpacePlacements::new(control.db(), paths.uuid(), LIMIT).unwrap();
        assert!(placements.lookup(space).unwrap().is_none());
    }

    const RESERVED_NAMESPACE: &str = "native_reserved_custody";
    let root = tempfile::tempdir().unwrap();
    let shard_root = root.path().join("0");
    brain_storage::ensure_dirs(&shard_root).unwrap();
    let layout = ShardPaths::at(&shard_root);
    let shared = Arc::new(MetadataDb::open(layout.metadata_db()).unwrap());
    let write = shared.write_txn().unwrap();
    let namespace =
        brain_metadata::namespace::namespace_intern_or_get(&write, RESERVED_NAMESPACE, 1).unwrap();
    write.commit().unwrap();
    let catalog = brain_storage::NamespaceCatalog::reconcile(
        &shard_root,
        &[(namespace.raw(), RESERVED_NAMESPACE.to_owned())],
    )
    .unwrap();
    let paths = catalog.lookup(namespace).unwrap();
    std::fs::create_dir_all(paths.root()).unwrap();
    let control = MetadataDb::open(paths.metadata_db()).unwrap();
    let placements = SpacePlacements::new(control.db(), paths.uuid(), LIMIT).unwrap();
    placements.initialize().unwrap();
    let reserved_space = SpaceId::from([48; 16]);
    let reserved_identity = SpaceIdentity::new(
        paths.uuid(),
        reserved_space,
        uuid::Uuid::from_bytes([49; 16]),
    )
    .unwrap();
    let registration = StagedSpaceRegistration::new(
        paths.uuid(),
        reserved_space,
        [48; 16],
        10,
        "reservation-only".into(),
        None,
    )
    .unwrap();
    let reservation = registration.reservation(reserved_identity).unwrap();
    let ReservePlacement::Reserved(reserved) = placements.reserve(reservation).unwrap() else {
        panic!("the fresh namespace must persist its first reservation");
    };
    assert_eq!(reserved.state(), PlacementState::Reserved);
    let (records, cursor) = placements
        .placement_page(None, NonZeroUsize::new(2).unwrap())
        .unwrap()
        .into_parts();
    assert_eq!(records, vec![reserved]);
    assert!(cursor.is_none());
    let custody_path = paths.spaces_keystore();
    assert_eq!(
        std::fs::symlink_metadata(&custody_path).unwrap_err().kind(),
        std::io::ErrorKind::NotFound
    );
    let replica_path = root
        .path()
        .join("replica")
        .join(paths.uuid().to_string())
        .join("spaces");
    drop(brain_crypto::FileReplica::new(&replica_path).unwrap());
    drop(control);
    drop(catalog);
    drop(shared);

    let key_config = crate::config::KeystoreConfig {
        dir: Some(root.path().join("keys")),
        replica_dir: Some(root.path().join("replica")),
        signing_seed: None,
    };
    let keys = Arc::new(super::super::keys::open(&key_config, root.path(), None).unwrap());
    let embedder = Arc::new(NativeFixtureEmbedder::default());
    let mut config = ShardSpawnConfig::new(root.path(), embedder)
        .with_fixture_key_sources()
        .with_generation_custody(Some(keys));
    config.rerank.enabled = false;
    let (handle, joiner) = spawn_fixture_shard(config).unwrap();
    let candidate = SpaceId::from([50; 16]);
    let caller = RequestCaller::from_scope(
        candidate,
        [7; 16],
        [8; 16],
        RESERVED_NAMESPACE.into(),
        brain_metadata::api_keys::bits::ENCODE,
    )
    .with_space_string("native-reservation-only".into());
    let outcome = handle
        .dispatch_op(
            RequestBody::SpaceCreate(SpaceCreateRequest {
                metadata: None,
                act_as: None,
                extraction: brain_protocol::ExtractionMode::Enabled,
            }),
            caller,
            tracing::Span::none(),
        )
        .await;
    assert!(
        matches!(
            &outcome,
            Err(DispatchError::Op(OpError::NamespaceStorageUnavailable { detail }))
                if detail.contains("keystore.unopenable")
                    && detail.contains("existing generation custody state is missing")
        ),
        "reservation-only create must fail closed: {outcome:?}"
    );
    drop(handle);
    tokio::task::spawn_blocking(move || joiner.join())
        .await
        .unwrap()
        .unwrap();

    assert_eq!(
        std::fs::symlink_metadata(&custody_path).unwrap_err().kind(),
        std::io::ErrorKind::NotFound
    );
    let control = MetadataDb::open(paths.metadata_db()).unwrap();
    let placements = SpacePlacements::new(control.db(), paths.uuid(), LIMIT).unwrap();
    assert_eq!(placements.lookup(reserved_space).unwrap(), Some(reserved));
    assert!(placements.lookup(candidate).unwrap().is_none());
    let (records, cursor) = placements
        .placement_page(None, NonZeroUsize::new(2).unwrap())
        .unwrap()
        .into_parts();
    assert_eq!(records, vec![reserved]);
    assert!(cursor.is_none());
}

#[tokio::test(flavor = "current_thread")]
async fn native_space_create_initializes_custody_for_the_first_space() {
    use super::super::ShardSpawnConfig;
    use brain_ops::DispatchOutcome;
    use brain_protocol::{RequestBody, ResponseBody, SpaceCreateRequest};

    const NAMESPACE_NAME: &str = "native_first_space";
    let root = tempfile::tempdir().unwrap();
    let shard_root = root.path().join("0");
    brain_storage::ensure_dirs(&shard_root).unwrap();
    let layout = ShardPaths::at(&shard_root);
    let shared = Arc::new(MetadataDb::open(layout.metadata_db()).unwrap());
    let txn = shared.write_txn().unwrap();
    let namespace =
        brain_metadata::namespace::namespace_intern_or_get(&txn, NAMESPACE_NAME, 1).unwrap();
    txn.commit().unwrap();
    let catalog = brain_storage::NamespaceCatalog::reconcile(
        &shard_root,
        &[(namespace.raw(), NAMESPACE_NAME.to_owned())],
    )
    .unwrap();
    let paths = catalog.lookup(namespace).unwrap();
    assert!(!paths.spaces_keystore().exists());
    drop(catalog);
    drop(shared);

    let key_config = crate::config::KeystoreConfig {
        dir: Some(root.path().join("keys")),
        replica_dir: Some(root.path().join("replica")),
        signing_seed: None,
    };
    let keys = Arc::new(super::super::keys::open(&key_config, root.path(), None).unwrap());
    let embedder = Arc::new(NativeFixtureEmbedder::default());
    let mut config = ShardSpawnConfig::new(root.path(), embedder)
        .with_fixture_key_sources()
        .with_generation_custody(Some(keys));
    config.rerank.enabled = false;
    let (handle, joiner) = spawn_fixture_shard(config).unwrap();
    let space = SpaceId::from([47; 16]);
    let caller = RequestCaller::from_scope(
        space,
        [7; 16],
        [8; 16],
        NAMESPACE_NAME.into(),
        brain_metadata::api_keys::bits::ENCODE,
    )
    .with_space_string("native-first-space".into());
    let outcome = handle
        .dispatch_op(
            RequestBody::SpaceCreate(SpaceCreateRequest {
                metadata: None,
                act_as: None,
                extraction: brain_protocol::ExtractionMode::Enabled,
            }),
            caller,
            tracing::Span::none(),
        )
        .await
        .unwrap();
    let DispatchOutcome::Single(ResponseBody::SpaceCreate(response)) = outcome else {
        panic!("SPACE_CREATE must return one create response")
    };
    assert!(response.created);
    assert_eq!(response.space, "native-first-space");
    drop(handle);
    tokio::task::spawn_blocking(move || joiner.join())
        .await
        .unwrap()
        .unwrap();

    assert!(paths.spaces_keystore().is_file());
    let control = MetadataDb::open(paths.metadata_db()).unwrap();
    let placements = SpacePlacements::new(control.db(), paths.uuid(), LIMIT).unwrap();
    assert!(placements.lookup(space).unwrap().is_some());
}

fn run_on_shard<F: Future<Output = ()> + 'static>(make: impl FnOnce() -> F + Send + 'static) {
    glommio::LocalExecutorBuilder::default()
        .spawn(move || async move {
            glommio::timer::timeout(Duration::from_secs(10), async move {
                make().await;
                Ok(())
            })
            .await
            .expect("shared resident fixture barrier timed out");
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn txn_owner_authority_pins_active_generation_before_admission() {
    use brain_ops::{handlers::txn::TxnAuthority, TxnStore};
    use brain_protocol::TxnBeginRequest;

    let fixture = Fixture::new();
    run_on_shard(move || async move {
        let (owner, _) = fixture.owner();
        let store = TxnStore::new();
        let connection_id = [0x91; 16];
        let caller = fixture
            .first_party_caller(fixture.first)
            .with_session_id(connection_id);
        let txn_id = [0x92; 16];
        let response = owner
            .clone()
            .begin_transaction(
                caller.clone(),
                TxnBeginRequest {
                    txn_id,
                    timeout_seconds: 30,
                    act_as: None,
                },
                &store,
            )
            .await
            .unwrap();
        assert_eq!(response.txn_id, txn_id);

        let authority = TxnAuthority::new(
            fixture.first,
            fixture.namespace,
            fixture.first.space(),
            caller.space_string.clone(),
            caller.mention_subject(),
            caller.trust_tier(),
            connection_id,
        )
        .unwrap();
        store
            .with_scoped_buffer(txn_id, &authority, |_| Ok(()))
            .expect("begin stores the owner-selected generation and actor");

        let missing_space = SpaceId::from([0x93; 16]);
        let missing_txn = [0x94; 16];
        let missing_caller = RequestCaller::from_scope(
            missing_space,
            [7; 16],
            [8; 16],
            NAMESPACE.into(),
            brain_metadata::api_keys::bits::ENCODE,
        )
        .with_session_id(connection_id);
        assert!(owner
            .clone()
            .begin_transaction(
                missing_caller,
                TxnBeginRequest {
                    txn_id: missing_txn,
                    timeout_seconds: 30,
                    act_as: None,
                },
                &store,
            )
            .await
            .is_err());
        assert!(matches!(
            store.scoped_authority_for_connection(missing_txn, connection_id),
            Err(brain_ops::OpError::TxnNotFound)
        ));

        let no_encode = RequestCaller::from_scope(
            fixture.first.space(),
            [7; 16],
            [8; 16],
            NAMESPACE.into(),
            brain_metadata::api_keys::bits::RECALL,
        )
        .with_session_id(connection_id);
        let denied_txn = [0x95; 16];
        assert!(matches!(
            owner
                .clone()
                .begin_transaction(
                    no_encode,
                    TxnBeginRequest {
                        txn_id: denied_txn,
                        timeout_seconds: 30,
                        act_as: None,
                    },
                    &store,
                )
                .await,
            Err(brain_ops::OpError::Unauthorized(_))
        ));
        assert!(matches!(
            store.scoped_authority_for_connection(denied_txn, connection_id),
            Err(brain_ops::OpError::TxnNotFound)
        ));
        owner.close().await;
    });
}

#[test]
fn txn_begun_with_act_as_commits_and_aborts_under_the_begin_scope() {
    use brain_ops::TxnStore;
    use brain_protocol::TxnBeginRequest;

    let fixture = Fixture::new();
    run_on_shard(move || async move {
        let (owner, drain) = fixture.owner();
        let store = Arc::new(TxnStore::new());
        let connection_id = [0xa1; 16];
        let delegated = fixture
            .caller(fixture.first, None)
            .with_session_id(connection_id);
        // The connection's own key: another namespace, no exact space here.
        let connection = RequestCaller::from_scope(
            SpaceId::from([0xa2; 16]),
            [7; 16],
            [8; 16],
            FOREIGN_NAMESPACE.into(),
            brain_metadata::api_keys::bits::ENCODE,
        )
        .with_session_id(connection_id);
        let unscoped = RequestCaller::from_scope(
            SpaceId::NIL,
            [7; 16],
            [8; 16],
            FOREIGN_NAMESPACE.into(),
            brain_metadata::api_keys::bits::ENCODE,
        )
        .with_session_id([0xa4; 16]);
        let other_connection = fixture
            .caller(fixture.first, None)
            .with_session_id([0xa4; 16]);
        for txn_id in [[0xa3; 16], [0xa5; 16]] {
            owner
                .clone()
                .begin_transaction(
                    delegated.clone(),
                    TxnBeginRequest {
                        txn_id,
                        timeout_seconds: 30,
                        act_as: None,
                    },
                    &store,
                )
                .await
                .unwrap();
        }

        let aborted = [0xa3; 16];
        assert!(matches!(
            owner
                .clone()
                .abort_transaction(unscoped.clone(), aborted, Arc::clone(&store))
                .await,
            Err(OpError::TxnNotFound)
        ));
        assert!(matches!(
            owner
                .clone()
                .abort_transaction(other_connection.clone(), aborted, Arc::clone(&store))
                .await,
            Err(OpError::TxnNotFound)
        ));

        let committed = [0xa5; 16];
        assert!(matches!(
            owner
                .clone()
                .commit_transaction(unscoped, committed, Arc::clone(&store))
                .await,
            Err(OpError::TxnNotFound)
        ));
        assert!(matches!(
            owner
                .clone()
                .commit_transaction(other_connection, committed, Arc::clone(&store))
                .await,
            Err(OpError::TxnNotFound)
        ));
        owner
            .clone()
            .abort_transaction(connection.clone(), aborted, Arc::clone(&store))
            .await
            .expect("the beginning connection aborts under the delegated scope");

        let committing = glommio::spawn_local(owner.clone().commit_transaction(
            connection,
            committed,
            Arc::clone(&store),
        ));
        deliver(drain.recv_async().await.unwrap(), &owner, Lsn(1));
        let response = committing
            .await
            .expect("the beginning connection commits under the delegated scope");
        assert_eq!(response.txn_id, committed);
        assert_eq!(response.operations_applied, 0);
        owner.close().await;
    });
}

#[test]
fn txn_abort_discards_buffer_after_space_delete() {
    use brain_ops::{handlers::txn::BufferedForget, TxnStore};
    use brain_protocol::{ForgetMode, SpaceDeleteRequest, TxnAbortResponse, TxnBeginRequest};

    let fixture = Fixture::new();
    run_on_shard(move || async move {
        let (owner, drain) = fixture.owner();
        let store = Arc::new(TxnStore::new());
        let connection_id = [0xa6; 16];
        let txn_id = [0xa7; 16];
        let caller = fixture
            .first_party_caller(fixture.first)
            .with_session_id(connection_id);
        owner
            .clone()
            .begin_transaction(
                caller.clone(),
                TxnBeginRequest {
                    txn_id,
                    timeout_seconds: 30,
                    act_as: None,
                },
                &store,
            )
            .await
            .unwrap();
        let authority = store
            .scoped_authority_for_connection(txn_id, connection_id)
            .unwrap();
        store
            .with_scoped_buffer(txn_id, &authority, |buffer| {
                buffer.push_forget(BufferedForget {
                    memory_id: fixture.memory(1),
                    mode: ForgetMode::Soft,
                    request_id: [0xa8; 16],
                    request_hash: [0xa9; 32],
                    created_at_unix_nanos: 1,
                    space_id: fixture.first.space(),
                })
            })
            .unwrap();

        let deleter = RequestCaller::from_scope(
            fixture.first.space(),
            [7; 16],
            [8; 16],
            NAMESPACE.into(),
            brain_metadata::api_keys::bits::FULL,
        )
        .with_operation_key([0xaa; 16]);
        let deleting = glommio::spawn_local(
            owner
                .clone()
                .delete_space(deleter, SpaceDeleteRequest { act_as: None }),
        );
        deliver(drain.recv_async().await.unwrap(), &owner, Lsn(1));
        assert!(deleting.await.unwrap().existed);

        let response = owner
            .clone()
            .abort_transaction(caller, txn_id, Arc::clone(&store))
            .await
            .unwrap();
        assert_eq!(
            response,
            TxnAbortResponse {
                txn_id,
                operations_discarded: 1,
            }
        );
        assert!(matches!(
            store.with_scoped_buffer(txn_id, &authority, |_| Ok(())),
            Err(OpError::TxnExpired)
        ));
        owner.close().await;
    });
}

#[test]
fn txn_owner_request_validation() {
    use brain_ops::{handlers::txn::TxnAuthority, TxnStore};

    use brain_protocol::{ForgetMode, ForgetRequest, RequestBody};
    use TransactionReaderPurpose::{Authority, Query};

    let fixture = Fixture::new();
    let reader = |request| {
        crate::shard::native_transaction_reader(&brain_ops::NativeRoute::of(
            request,
            fixture.first.space(),
        ))
    };
    let txn_id = [0x98; 16];
    assert!(matches!(
        reader(RequestBody::Recall(isolation::recall_request(Some(txn_id)))),
        Some((id, Query)) if id == txn_id
    ));
    assert!(matches!(
        reader(RequestBody::Forget(ForgetRequest {
            memory_id: 1,
            mode: ForgetMode::Soft,
            txn_id: Some(txn_id),
            act_as: None,
        })),
        Some((id, Authority)) if id == txn_id
    ));
    assert!(reader(RequestBody::Recall(isolation::recall_request(None))).is_none());

    run_on_shard(move || async move {
        let (owner, _) = fixture.owner();
        let store = Arc::new(TxnStore::new());
        let connection_id = [0x97; 16];
        let caller = fixture
            .first_party_caller(fixture.first)
            .with_session_id(connection_id);
        owner
            .clone()
            .begin_transaction(
                caller.clone(),
                brain_protocol::TxnBeginRequest {
                    txn_id,
                    timeout_seconds: 30,
                    act_as: None,
                },
                &store,
            )
            .await
            .unwrap();
        let sample = owner.registry_sample();
        assert_eq!(sample.reads(), 0);
        assert_eq!(sample.read_reopens(), 0);
        let expected = TxnAuthority::new(
            fixture.first,
            fixture.namespace,
            fixture.first.space(),
            caller.space_string.clone(),
            caller.mention_subject(),
            caller.trust_tier(),
            connection_id,
        )
        .unwrap();

        let (resolved, key) = owner
            .transaction_caller(caller.clone(), txn_id, Arc::clone(&store))
            .await
            .unwrap();
        assert_eq!(
            key,
            SlotKey::new(fixture.namespace, fixture.first.space()).unwrap()
        );
        assert_eq!(resolved.space_id, expected.space());
        assert_eq!(resolved.space_string, expected.space_string());
        assert_eq!(resolved.mention_subject(), expected.subject());
        assert_eq!(resolved.trust_tier(), expected.tier());
        assert_eq!(resolved.connection_id, connection_id);
        let sample = owner.registry_sample();
        assert_eq!(sample.reads(), 0);
        assert_eq!(sample.read_reopens(), 0);

        let (authority, reader) = owner
            .clone()
            .authorize_transaction_request_with_reader(
                caller.clone(),
                txn_id,
                Arc::clone(&store),
                TransactionReaderPurpose::Query,
            )
            .await
            .unwrap();
        assert_eq!(authority, expected);
        assert_eq!(reader.identity(), fixture.first);
        let sample = owner.registry_sample();
        assert_eq!(sample.reads(), 1);
        assert_eq!(sample.read_reopens(), 0);
        let sibling = fixture
            .first_party_caller(fixture.sibling)
            .with_session_id(connection_id);
        assert!(matches!(
            owner
                .clone()
                .authorize_transaction_request_with_reader(
                    sibling,
                    txn_id,
                    Arc::clone(&store),
                    TransactionReaderPurpose::Query
                )
                .await,
            Err(brain_ops::OpError::TxnNotFound)
        ));
        let sample = owner.registry_sample();
        assert_eq!(sample.reads(), 1);
        assert_eq!(sample.read_reopens(), 0);
        store
            .with_scoped_buffer(txn_id, &expected, |_| Ok(()))
            .expect("a sibling attempt must leave the frozen buffer available");
        owner.close().await;
    });
}

#[test]
fn read_refused_at_permit_counts_nothing() {
    use brain_ops::error::BackpressureCause;
    use brain_protocol::MemoryInspectRequest;

    let fixture = Fixture::new();
    run_on_shard(move || async move {
        let (owner, _) = fixture.owner();
        let caller = fixture.first_party_caller(fixture.first);
        let key = SlotKey::new(fixture.namespace, caller.space_id).unwrap();
        let published = owner
            .published(key, JobClass::Foreground, None)
            .await
            .unwrap();
        planning_builds_settled(&owner, key).await;

        for draining in [true, false] {
            let mut held_reads = Vec::new();
            if draining {
                // The published handle pins the records, so inject the typed
                // permit refusal at the boundary where the registry handles it.
                owner.registry.refuse_next_reads_as_draining(2);
            } else {
                for _ in 0..published.records().read_capacity().get() {
                    held_reads.push(published.read().unwrap());
                }
            }
            let before = owner.registry_sample();
            let error = owner
                .clone()
                .inspect(
                    caller.clone(),
                    MemoryInspectRequest {
                        limit: None,
                        cursors: Default::default(),
                        trace: false,
                        memory_id: fixture.memory(1).raw(),
                        section_limit: None,
                        as_of: None,
                        include: Vec::new(),
                        act_as: None,
                    },
                )
                .await
                .unwrap_err();
            match (draining, &error) {
                (
                    _,
                    OpError::SpaceWriteBackpressure {
                        cause: BackpressureCause::Busy,
                        ..
                    },
                ) => assert!(error.retry_after_ms().is_some()),
                (_, error) => panic!("unexpected read permit refusal: {error:?}"),
            }
            assert_eq!(
                format!("{:?}", owner.registry_sample()),
                format!("{before:?}"),
                "read permit refusal changed the registry sample (draining={draining})",
            );
        }
        drop(published);
        owner.close().await;
    });
}

#[test]
fn read_refused_at_permit_counts_nothing_until_reresolve_admits_it() {
    let fixture = Fixture::new();
    run_on_shard(move || async move {
        let (owner, _) = fixture.owner();
        let caller = fixture.first_party_caller(fixture.first);
        let key = SlotKey::new(fixture.namespace, caller.space_id).unwrap();
        drop(
            owner
                .published(key, JobClass::Foreground, None)
                .await
                .unwrap(),
        );

        owner.registry.refuse_next_reads_as_draining(1);
        let read = owner
            .registry
            .acquire_read(
                key,
                JobClass::Foreground,
                std::time::Instant::now() + Duration::from_secs(5),
                None,
            )
            .await
            .expect("one draining refusal must be retried");
        drop(read);
        owner.close().await;
    });
}

#[test]
fn txn_reader_foreign_generation_counts_no_read() {
    use brain_ops::{handlers::txn::TxnAuthority, TxnStore};

    let fixture = Fixture::new();
    run_on_shard(move || async move {
        let (owner, _) = fixture.owner();
        let connection_id = [0xa7; 16];
        let caller = fixture
            .first_party_caller(fixture.first)
            .with_session_id(connection_id);
        let store = Arc::new(TxnStore::new());
        let txn_id = [0xa8; 16];
        let foreign = SpaceIdentity::new(
            fixture.first.namespace(),
            fixture.first.space(),
            uuid::Uuid::from_bytes([0xa9; 16]),
        )
        .unwrap();
        let authority = TxnAuthority::new(
            foreign,
            fixture.namespace,
            caller.space_id,
            caller.space_string.clone(),
            caller.mention_subject(),
            caller.trust_tier(),
            connection_id,
        )
        .unwrap();
        store.begin_scoped(txn_id, 30, authority).unwrap();
        let key = SlotKey::new(fixture.namespace, caller.space_id).unwrap();

        for state in ["cold", "resident"] {
            if state == "resident" {
                assert_eq!(
                    owner
                        .published(key, JobClass::Foreground, None)
                        .await
                        .unwrap()
                        .identity(),
                    fixture.first
                );
                planning_builds_settled(&owner, key).await;
            }
            let before = owner.registry_sample();
            let result = owner
                .clone()
                .authorize_transaction_request_with_reader(
                    caller.clone(),
                    txn_id,
                    Arc::clone(&store),
                    TransactionReaderPurpose::Query,
                )
                .await;
            assert_eq!(
                format!("{:?}", owner.registry_sample()),
                format!("{before:?}"),
                "{state} space",
            );
            assert!(matches!(result, Err(OpError::TxnNotFound)), "{state} space");
        }
        owner.close().await;
    });
}

#[test]
fn txn_terminal_reader_counts_no_read() {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::Instant;

    use brain_ops::{clock::TxnClock, handlers::txn::ScopedCommitClaim, TxnStore};

    struct TestClock {
        start: Instant,
        advanced: AtomicBool,
    }

    impl TxnClock for TestClock {
        fn monotonic_now(&self) -> Instant {
            if self.advanced.load(Ordering::Relaxed) {
                self.start + Duration::from_secs(2)
            } else {
                self.start
            }
        }

        fn unix_nanos(&self) -> u64 {
            1
        }
    }

    let fixture = Fixture::new();
    run_on_shard(move || async move {
        let (owner, _) = fixture.owner();
        let connection_id = [0xaa; 16];
        let caller = fixture
            .first_party_caller(fixture.first)
            .with_session_id(connection_id);
        let authority = TxnAuthority::new(
            fixture.first,
            fixture.namespace,
            caller.space_id,
            caller.space_string.clone(),
            caller.mention_subject(),
            caller.trust_tier(),
            connection_id,
        )
        .unwrap();
        let clock = Arc::new(TestClock {
            start: Instant::now(),
            advanced: AtomicBool::new(false),
        });
        let store = Arc::new(TxnStore::with_clock(clock.clone()));
        let aborted = [0xab; 16];
        let expired = [0xac; 16];
        let committing = [0xad; 16];
        for (txn_id, timeout) in [(aborted, 30), (expired, 1), (committing, 30)] {
            store
                .begin_scoped(txn_id, timeout, authority.clone())
                .unwrap();
        }
        owner
            .clone()
            .abort_transaction(caller.clone(), aborted, Arc::clone(&store))
            .await
            .unwrap();
        assert!(matches!(
            store
                .claim_scoped_for_commit(committing, &authority)
                .unwrap(),
            ScopedCommitClaim::Claimed { .. }
        ));
        clock.advanced.store(true, Ordering::Relaxed);

        for (state, txn_id) in [
            ("aborted", aborted),
            ("expired", expired),
            ("committing", committing),
        ] {
            let reads_before = owner.registry_sample().reads();
            let result = owner
                .clone()
                .authorize_transaction_request_with_reader(
                    caller.clone(),
                    txn_id,
                    Arc::clone(&store),
                    TransactionReaderPurpose::Query,
                )
                .await;
            assert_eq!(owner.registry_sample().reads(), reads_before, "{state}");
            assert!(matches!(result, Err(OpError::TxnExpired)), "{state}");
        }
        owner.close().await;
    });
}

/// A shard sizes its space registry from the machine bounds it is spawned
/// with: bounds that pay for every fixture space keep all of them resident
/// at once, so opening one never evicts another.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_shard_keeps_resident_every_space_its_spawn_bounds_pay_for() {
    use super::super::ShardSpawnConfig;

    let fixture = Fixture::new();
    let callers = [fixture.first, fixture.sibling, fixture.knowledge]
        .map(|identity| fixture.first_party_caller(identity));
    let Fixture {
        _root: root,
        stores,
        keys,
        ..
    } = fixture;
    drop(stores);
    let config = ShardSpawnConfig::new(root.path(), Arc::new(NativeFixtureEmbedder::default()))
        .with_fixture_key_sources()
        .with_generation_custody(Some(keys))
        .with_fixture_extractor_drain_disabled();
    let (handle, joiner) = spawn_fixture_shard(config).unwrap();
    for (n, caller) in (1u8..).zip(callers) {
        handle
            .dispatch_op(
                brain_protocol::RequestBody::TxnBegin(brain_protocol::TxnBeginRequest {
                    txn_id: [n; 16],
                    timeout_seconds: 30,
                    act_as: None,
                }),
                caller,
                tracing::Span::none(),
            )
            .await
            .unwrap();
    }
    let sample = handle.space_registry_sample().await.unwrap();
    assert_eq!(
        (sample.cold_opens(), sample.evictions()),
        (FIXTURE_SPACES, 0),
        "every fixture space opened once and stayed resident"
    );

    drop(handle);
    tokio::task::spawn_blocking(move || joiner.join())
        .await
        .unwrap()
        .unwrap();
}

/// A wall-time budget no loaded host exhausts: the checks below are about
/// which transaction a reasoning read may use, not how fast it runs.
const AUTHORIZED_READ_BUDGET_MS: u32 = 30_000;

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn native_reasoning_reads_only_an_authorized_transaction() {
    use super::super::{DispatchError, ShardSpawnConfig};
    use brain_ops::DispatchOutcome;
    use brain_protocol::{
        ObservationInput, PlanBudget, PlanRequest, PlanState, ReasonRequest, RequestBody,
    };

    let fixture = Fixture::new();
    let caller = fixture
        .first_party_caller(fixture.first)
        .with_session_id([0xaa; 16]);
    let Fixture {
        _root: root,
        stores,
        keys,
        ..
    } = fixture;
    drop(stores);
    let config = ShardSpawnConfig::new(root.path(), Arc::new(NativeFixtureEmbedder::default()))
        .with_fixture_key_sources()
        .with_generation_custody(Some(keys))
        .with_fixture_extractor_drain_disabled();
    let (handle, joiner) = spawn_fixture_shard(config).unwrap();
    let txn_id = [0xab; 16];
    handle
        .dispatch_op(
            RequestBody::TxnBegin(brain_protocol::TxnBeginRequest {
                txn_id,
                timeout_seconds: 30,
                act_as: None,
            }),
            caller.clone(),
            tracing::Span::none(),
        )
        .await
        .unwrap();

    let requests = [
        (
            "PLAN",
            RequestBody::Plan(PlanRequest {
                start: PlanState::ByMemoryId(0),
                goal: PlanState::ByMemoryId(0),
                budget: PlanBudget {
                    max_steps: 1,
                    max_wall_time_ms: AUTHORIZED_READ_BUDGET_MS,
                    max_branches_explored: 1,
                },
                strategy_hint: None,
                session_filter: None,
                txn_id: Some(txn_id),
                trace: false,
                act_as: None,
            }),
        ),
        (
            "REASON",
            RequestBody::Reason(ReasonRequest {
                observation: ObservationInput::ByMemoryId(0),
                depth: 1,
                confidence_threshold: 0.0,
                session_filter: None,
                max_inferences: 1,
                budget_wall_time_ms: AUTHORIZED_READ_BUDGET_MS,
                txn_id: Some(txn_id),
                trace: false,
                act_as: None,
            }),
        ),
    ];
    for (name, request) in requests {
        let unauthorized = handle
            .dispatch_op(
                request.clone(),
                caller.clone().with_session_id([0xcc; 16]),
                tracing::Span::none(),
            )
            .await;
        assert!(
            matches!(unauthorized, Err(DispatchError::Op(OpError::TxnNotFound))),
            "{name}: {unauthorized:?}"
        );
        let result = handle
            .dispatch_op(request, caller.clone(), tracing::Span::none())
            .await;
        assert!(
            matches!(&result, Ok(DispatchOutcome::Stream(frames)) if !frames.is_empty()),
            "{name}: {result:?}"
        );
    }

    drop(handle);
    tokio::task::spawn_blocking(move || joiner.join())
        .await
        .unwrap()
        .unwrap();
}

#[test]
fn native_txn_encode_admission() {
    use brain_ops::handlers::txn::BufferedEncode;
    use brain_ops::TxnStore;

    let fixture = Fixture::new();
    run_on_shard(move || async move {
        let (owner, _) = fixture.owner();
        let store = TxnStore::new();
        let connection_id = [0xD1; 16];
        let caller = fixture
            .first_party_caller(fixture.first)
            .with_session_id(connection_id);
        let txn_id = [0xD2; 16];
        owner
            .clone()
            .begin_transaction(
                caller.clone(),
                brain_protocol::TxnBeginRequest {
                    txn_id,
                    timeout_seconds: 30,
                    act_as: None,
                },
                &store,
            )
            .await
            .unwrap();
        let subject = MemorySubject::for_scope(
            fixture.namespace,
            fixture.first.space(),
            caller.mention_subject(),
        )
        .unwrap();
        let authority = transaction_authority(
            fixture.first,
            fixture.namespace,
            subject.map(MemorySubject::subject),
            caller.trust_tier(),
            &caller,
        )
        .unwrap();
        let memory_id = fixture.memory(31);
        let session_id = SessionId::from(32);
        let request_id = [0xD3; 16];
        let request_hash = [0xD4; 32];
        let metadata = MemoryMetadata::new_active(
            memory_id,
            fixture.namespace,
            fixture.first.space(),
            session_id,
            memory_id.slot(),
            memory_id.version(),
            subject,
            caller.trust_tier(),
            MemoryKind::Episodic,
            [0xD5; 16],
            0.5,
            5,
            100,
        );
        let buffered = BufferedEncode {
            source_context: None,
            source: None,
            memory_id,
            metadata,
            text: "scoped native encode".into(),
            vector: VECTOR,
            edges: Vec::new(),
            kind: MemoryKind::Episodic,
            session_id,
            salience_initial: 0.5,
            fingerprint: [0xD5; 16],
            request_id,
            request_hash,
            content_hash: *blake3::hash(b"scoped native encode").as_bytes(),
            space_id: fixture.first.space(),
            subject,
            tier: caller.trust_tier(),
        };
        assert_eq!(
            store
                .admit_scoped_encode(txn_id, &authority, buffered.clone())
                .unwrap(),
            memory_id
        );
        assert_eq!(
            store
                .scoped_encode_replay(txn_id, &authority, request_id, request_hash)
                .unwrap(),
            Some(memory_id)
        );

        let sibling_caller = fixture
            .first_party_caller(fixture.sibling)
            .with_session_id(connection_id);
        let sibling_authority = transaction_authority(
            fixture.sibling,
            fixture.namespace,
            subject.map(MemorySubject::subject),
            sibling_caller.trust_tier(),
            &sibling_caller,
        )
        .unwrap();
        assert!(matches!(
            store.admit_scoped_encode(txn_id, &sibling_authority, buffered),
            Err(OpError::TxnNotFound)
        ));
        assert_eq!(
            store
                .with_scoped_buffer(txn_id, &authority, |buffer| Ok(buffer.ops_count()))
                .unwrap(),
            1,
            "sibling authority cannot append to the target transaction"
        );
    });
}

#[test]
fn space_transaction_commit_refuses_foreign_operation_and_restores_buffer() {
    use brain_ops::handlers::txn::{BufferedForget, TxnAuthority};
    use brain_ops::TxnStore;
    use brain_protocol::envelope::request::ForgetMode;

    let fixture = Fixture::new();
    run_on_shard(move || async move {
        let (owner, drain) = fixture.owner();
        let store = Arc::new(TxnStore::new());
        let caller = fixture
            .first_party_caller(fixture.first)
            .with_session_id([0xE1; 16]);
        let transaction_id = [0xE2; 16];
        owner
            .clone()
            .begin_transaction(
                caller.clone(),
                brain_protocol::TxnBeginRequest {
                    txn_id: transaction_id,
                    timeout_seconds: 30,
                    act_as: None,
                },
                &store,
            )
            .await
            .unwrap();
        let authority = TxnAuthority::new(
            fixture.first,
            fixture.namespace,
            fixture.first.space(),
            caller.space_string.clone(),
            caller.mention_subject(),
            caller.trust_tier(),
            caller.connection_id,
        )
        .unwrap();
        store
            .with_scoped_buffer(transaction_id, &authority, |buffer| {
                buffer
                    .push_forget(BufferedForget {
                        memory_id: fixture.memory(71),
                        mode: ForgetMode::Soft,
                        request_id: [0xE3; 16],
                        request_hash: [0xE4; 32],
                        created_at_unix_nanos: 100,
                        space_id: fixture.sibling.space(),
                    })
                    .unwrap();
                Ok(())
            })
            .unwrap();

        assert!(matches!(
            owner
                .clone()
                .commit_transaction(caller, transaction_id, Arc::clone(&store))
                .await,
            Err(OpError::InvalidRequest(_))
        ));
        assert!(drain.try_recv().is_err(), "refusal must precede WAL append");
        assert_eq!(
            store
                .with_scoped_buffer(transaction_id, &authority, |buffer| Ok(buffer.ops_count()))
                .unwrap(),
            1,
            "unsupported commit must restore the original transaction buffer"
        );
        owner.close().await;
    });
}

#[test]
fn space_transaction_commit_writes_exact_group_and_replays_response() {
    use brain_ops::handlers::txn::{
        BufferedEncode, BufferedForget, BufferedLink, BufferedUnlink, TxnAuthority,
    };
    use brain_ops::TxnStore;
    use brain_protocol::envelope::request::ForgetMode;
    use brain_storage::wal::payload::SpaceTransactionOperationPayload as WalOperation;

    let fixture = Fixture::new();
    run_on_shard(move || async move {
        let (owner, drain) = fixture.owner();
        let store = Arc::new(TxnStore::new());
        let caller = fixture
            .first_party_caller(fixture.first)
            .with_session_id([0xE5; 16]);
        let transaction_id = [0xE6; 16];
        owner
            .clone()
            .begin_transaction(
                caller.clone(),
                brain_protocol::TxnBeginRequest {
                    txn_id: transaction_id,
                    timeout_seconds: 30,
                    act_as: None,
                },
                &store,
            )
            .await
            .unwrap();
        let subject = MemorySubject::for_scope(
            fixture.namespace,
            fixture.first.space(),
            caller.mention_subject(),
        )
        .unwrap();
        let authority = TxnAuthority::new(
            fixture.first,
            fixture.namespace,
            fixture.first.space(),
            caller.space_string.clone(),
            subject.map(MemorySubject::subject),
            caller.trust_tier(),
            caller.connection_id,
        )
        .unwrap();
        let make_encode = |slot, request_id, request_hash, ingested_at| {
            let memory_id = fixture.memory(slot);
            BufferedEncode {
                source_context: None,
                source: None,
                memory_id,
                metadata: MemoryMetadata::new_active(
                    memory_id,
                    fixture.namespace,
                    fixture.first.space(),
                    SessionId::from(73),
                    memory_id.slot(),
                    memory_id.version(),
                    subject,
                    caller.trust_tier(),
                    MemoryKind::Episodic,
                    [0xE7; 16],
                    0.5,
                    u32::try_from(TEXT.len()).unwrap(),
                    ingested_at,
                ),
                text: TEXT.into(),
                vector: VECTOR,
                edges: Vec::new(),
                kind: MemoryKind::Episodic,
                session_id: SessionId::from(73),
                salience_initial: 0.5,
                fingerprint: [0xE7; 16],
                request_id,
                request_hash,
                content_hash: *blake3::hash(TEXT.as_bytes()).as_bytes(),
                space_id: fixture.first.space(),
                subject,
                tier: caller.trust_tier(),
            }
        };
        let first_memory = fixture.memory(72);
        let second_memory = fixture.memory(74);
        store
            .admit_scoped_encode(
                transaction_id,
                &authority,
                make_encode(72, [0xE8; 16], [0xE9; 32], 100),
            )
            .unwrap();
        store
            .admit_scoped_encode(
                transaction_id,
                &authority,
                make_encode(74, [0xEA; 16], [0xEB; 32], 101),
            )
            .unwrap();
        store
            .with_scoped_buffer(transaction_id, &authority, |buffer| {
                buffer.push_link(BufferedLink {
                    source: first_memory,
                    target: second_memory,
                    kind: brain_core::EdgeKind::Caused,
                    weight: 0.7,
                    request_id: [0xEC; 16],
                    request_hash: [0xED; 32],
                    created_at_unix_nanos: 102,
                    space_id: fixture.first.space(),
                })?;
                buffer.push_unlink(BufferedUnlink {
                    source: second_memory,
                    target: first_memory,
                    kind: brain_core::EdgeKind::Supports,
                    request_id: [0xEE; 16],
                    request_hash: [0xEF; 32],
                    created_at_unix_nanos: 103,
                    space_id: fixture.first.space(),
                })?;
                buffer.push_forget(BufferedForget {
                    memory_id: first_memory,
                    mode: ForgetMode::Soft,
                    request_id: [0xF0; 16],
                    request_hash: [0xF1; 32],
                    created_at_unix_nanos: 104,
                    space_id: fixture.first.space(),
                })?;
                Ok(())
            })
            .unwrap();

        let committing = glommio::spawn_local(owner.clone().commit_transaction(
            caller.clone(),
            transaction_id,
            Arc::clone(&store),
        ));
        let message = drain.recv_async().await.unwrap();
        let [record] = message.records.as_slice() else {
            panic!("transaction must append one WAL group");
        };
        assert_eq!(
            record.kind,
            brain_storage::wal::kinds::WalRecordKind::SpaceTransaction
        );
        let payload =
            brain_storage::wal::payload::SpaceTransactionPayload::decode(&record.payload).unwrap();
        assert_eq!(payload.identity(), fixture.first);
        assert_eq!(payload.operations().len(), 2);
        assert_eq!(payload.members().len(), 5);
        for (index, member) in payload.members().iter().enumerate() {
            match (index, member.payload()) {
                (0 | 1, WalOperation::Encode(encoded)) => {
                    let body = encoded.body_for(fixture.first, fixture.namespace).unwrap();
                    assert!(body.sealed_source_context.is_empty());
                }
                (2, WalOperation::Link(_)) => assert_eq!(member.timestamp_ns(), 102),
                (3, WalOperation::Unlink(_)) => assert_eq!(member.timestamp_ns(), 103),
                (4, WalOperation::Forget(_)) => assert_eq!(member.timestamp_ns(), 104),
                (
                    _,
                    WalOperation::Encode(_)
                    | WalOperation::Link(_)
                    | WalOperation::Unlink(_)
                    | WalOperation::Forget(_)
                    | WalOperation::Restore(_)
                    | WalOperation::Reclaim(_)
                    | WalOperation::Requeue(_)
                    | WalOperation::SchemaPage(_)
                    | WalOperation::Backfill(_)
                    | WalOperation::ForgetSession { .. }
                    | WalOperation::CreateSession { .. }
                    | WalOperation::DeleteSession { .. },
                ) => {
                    panic!("unexpected WAL operation at member {index}");
                }
            }
        }
        deliver(message, &owner, Lsn(1));
        let committed = committing.await.unwrap();
        assert_eq!(committed.txn_id, transaction_id);
        assert_eq!(committed.operations_applied, 5);

        let visible = owner
            .clone()
            .inspect(
                caller.clone(),
                MemoryInspectRequest {
                    limit: None,
                    cursors: Default::default(),
                    trace: false,
                    memory_id: second_memory.raw(),
                    section_limit: None,
                    as_of: None,
                    include: Vec::new(),
                    act_as: None,
                },
            )
            .await
            .unwrap();
        assert_eq!(visible.text, TEXT);
        assert_eq!(
            owner
                .clone()
                .commit_transaction(caller, transaction_id, store)
                .await
                .unwrap(),
            committed,
            "repeated commit must replay the cached terminal response"
        );
        owner.close().await;
    });
}

fn deliver(message: WalAppendMessage, owner: &SpaceOperations, lsn: Lsn) {
    WalReplyDisposition::for_records(&message.records).complete(
        &owner.watermark,
        message.reply,
        Ok(vec![brain_storage::wal::DurableLsn::fixture(lsn)]),
    );
}

/// Waits until the resident space at `key` wants no planning build (facet
/// counts or term summary) and runs none, so its lane holds only the jobs the
/// caller submits next. A resident space builds its planning counts in the
/// background through lane jobs of its own.
pub async fn planning_builds_settled(owner: &Arc<SpaceOperations>, key: SlotKey) {
    let until = std::time::Instant::now() + Duration::from_secs(3);
    loop {
        let published = owner.registry.resident(key).expect("a resident space");
        let records = published.records();
        let settled = !records.facet_counts_wanted()
            && !records.term_summary_wanted()
            && owner
                .admit_term_summary_build(published.identity())
                .is_some();
        if settled {
            return;
        }
        assert!(
            std::time::Instant::now() < until,
            "the space's planning builds never settled"
        );
        glommio::timer::sleep(Duration::from_millis(1)).await;
    }
}

fn expect_payload(message: &WalAppendMessage, identity: SpaceIdentity) {
    let [record] = message.records.as_slice() else {
        panic!("a native ENCODE must issue one WAL record");
    };
    assert_eq!(record.kind, WalRecordKind::SpaceEncode);
    assert_eq!(record.flags, 0);
    assert_eq!(record.lsn, Lsn::ZERO);
    assert_eq!(
        SpaceEncodePayload::decode(&record.payload)
            .unwrap()
            .identity(),
        identity
    );
}

fn content_query(
    identity: SpaceIdentity,
    namespace: NamespaceId,
    request: u8,
    digest: u8,
    schema: bool,
) -> ContentHitQuery {
    ContentHitQuery::new(ContentHitQueryInput {
        identity,
        namespace,
        request_id: RequestId::from([request; 16]),
        request_digest: [digest; 32],
        content_hash: *blake3::hash(TEXT.as_bytes()).as_bytes(),
        session_id: SessionId::NONE,
        subject: None,
        tier: TrustTier::Observed,
        has_active_schema: schema,
    })
    .unwrap()
}

#[test]
fn counted_content_hit_uses_true_sibling_generations_without_wal_or_new_keys() {
    let fixture = Fixture::new();
    run_on_shard(move || async move {
        let first = fixture.caller(fixture.first, None);
        assert_eq!(fixture.first.namespace(), fixture.sibling.namespace());
        let (probe, probe_drain) = fixture.owner();
        assert!(probe
            .clone()
            .content_hit(
                first.clone(),
                content_query(fixture.first, fixture.namespace, 40, 41, true)
            )
            .await
            .unwrap()
            .is_none());
        assert!(probe_drain.try_recv().is_err());
        assert_eq!(probe.watermark.load(), 0);
        probe.close().await;
        fixture.stored(fixture.first, |operation, keys, binding| {
            assert!(!operation.content_hit_mac_present(None).unwrap());
            assert!(keys.replay_payload_key(binding, None).is_err());
        });
        let (owner, drain) = fixture.owner();
        for (identity, lsn) in [(fixture.first, 1), (fixture.sibling, 2)] {
            let caller = fixture.caller(identity, None);
            let intent = fixture.intent_with_content_hash(
                identity,
                &caller,
                1,
                RequestId::from([lsn as u8; 16]),
                lsn as u8,
                Some(*blake3::hash(TEXT.as_bytes()).as_bytes()),
            );
            let task = glommio::spawn_local(owner.clone().persist_encode(caller, intent));
            let message = drain.recv_async().await.unwrap();
            expect_payload(&message, identity);
            deliver(message, &owner, Lsn(lsn));
            task.await.unwrap();
        }
        let before = owner.watermark.load();
        let first_receipt = owner
            .clone()
            .content_hit(
                first.clone(),
                content_query(fixture.first, fixture.namespace, 40, 41, true),
            )
            .await
            .unwrap()
            .unwrap();
        let sibling = fixture.caller(fixture.sibling, None);
        let second_receipt = owner
            .clone()
            .content_hit(
                sibling.clone(),
                content_query(fixture.sibling, fixture.namespace, 40, 42, false),
            )
            .await
            .unwrap()
            .unwrap();
        assert!(first_receipt.was_deduplicated());
        assert!(second_receipt.was_deduplicated());
        assert_eq!(first_receipt.identity(), fixture.first);
        assert_eq!(second_receipt.identity(), fixture.sibling);
        assert_eq!(first_receipt.memory_id(), second_receipt.memory_id());
        assert_eq!(first_receipt.source_lsn(), Lsn(1));
        assert_eq!(second_receipt.source_lsn(), Lsn(2));
        assert_eq!(first_receipt.lsn(), Lsn::ZERO);
        assert_eq!(second_receipt.lsn(), Lsn::ZERO);
        let changed_actor = fixture.caller(fixture.first, Some(SubjectId::from_bytes([9; 16])));
        let changed_tier = RequestCaller::from_scope(
            fixture.first.space(),
            [7; 16],
            [0; 16],
            NAMESPACE.into(),
            brain_metadata::api_keys::bits::ENCODE,
        );
        for caller in [changed_actor, changed_tier] {
            assert!(matches!(
                owner
                    .clone()
                    .content_hit(
                        caller,
                        content_query(fixture.first, fixture.namespace, 40, 41, true),
                    )
                    .await,
                Err(OpError::Unauthorized(_))
            ));
        }
        assert_eq!(
            owner
                .clone()
                .content_hit(
                    first.clone(),
                    content_query(fixture.first, fixture.namespace, 40, 41, false)
                )
                .await
                .unwrap(),
            Some(first_receipt)
        );
        assert!(matches!(
            owner
                .clone()
                .content_hit(
                    first,
                    content_query(fixture.first, fixture.namespace, 40, 43, false)
                )
                .await,
            Err(OpError::Conflict(_))
        ));
        let other_subject = fixture.first_party_caller(fixture.sibling);
        let mut other_query = content_query(fixture.sibling, fixture.namespace, 44, 45, false);
        other_query.subject = MemorySubject::for_scope(
            fixture.namespace,
            other_subject.space_id,
            other_subject.mention_subject(),
        )
        .unwrap();
        other_query.tier = other_subject.trust_tier();
        assert!(owner
            .clone()
            .content_hit(other_subject, other_query)
            .await
            .unwrap()
            .is_none());
        assert!(drain.try_recv().is_err());
        assert_eq!(owner.watermark.load(), before);
        owner.close().await;
        let (reopened, reopen_drain) = fixture.owner();
        assert_eq!(
            reopened
                .clone()
                .content_hit(
                    sibling,
                    content_query(fixture.sibling, fixture.namespace, 40, 42, true)
                )
                .await
                .unwrap(),
            Some(second_receipt)
        );
        assert!(reopen_drain.try_recv().is_err());
        reopened.close().await;
    });
}

#[test]
fn counted_content_hit_checks_authority() {
    let fixture = Fixture::new();
    run_on_shard(move || async move {
        let (owner, drain) = fixture.owner();
        let no_write = RequestCaller::from_scope(
            fixture.first.space(),
            [7; 16],
            [8; 16],
            NAMESPACE.into(),
            brain_metadata::api_keys::bits::RECALL,
        );
        assert!(matches!(
            owner
                .clone()
                .content_hit(
                    no_write,
                    content_query(fixture.first, fixture.namespace, 40, 41, false)
                )
                .await,
            Err(OpError::Unauthorized(_))
        ));
        let foreign = RequestCaller::from_scope(
            fixture.first.space(),
            [7; 16],
            [8; 16],
            FOREIGN_NAMESPACE.into(),
            brain_metadata::api_keys::bits::ENCODE,
        );
        assert!(owner
            .clone()
            .content_hit(
                foreign,
                content_query(fixture.first, fixture.namespace, 40, 41, false)
            )
            .await
            .is_err());
        let caller = fixture.caller(fixture.first, None);
        assert!(owner
            .clone()
            .content_hit(
                caller.clone(),
                content_query(fixture.first, fixture.namespace, 40, 41, false)
            )
            .await
            .unwrap()
            .is_none());
        let stale = SpaceIdentity::new(
            fixture.first.namespace(),
            fixture.first.space(),
            uuid::Uuid::from_bytes([99; 16]),
        )
        .unwrap();
        assert!(matches!(
            owner
                .clone()
                .content_hit(
                    caller.clone(),
                    content_query(stale, fixture.namespace, 42, 43, false)
                )
                .await,
            Err(OpError::Unauthorized(_))
        ));
        assert!(owner
            .clone()
            .content_hit(
                caller,
                content_query(fixture.first, fixture.namespace, 40, 41, false)
            )
            .await
            .unwrap()
            .is_none());
        assert!(drain.try_recv().is_err());
        assert_eq!(owner.watermark.load(), 0);
        owner.close().await;
    });
}

#[derive(Default)]
struct NativeFixtureEmbedder {
    calls: std::sync::atomic::AtomicUsize,
    race_started: std::sync::atomic::AtomicBool,
    embedding_paused: tokio::sync::Notify,
    resume_embedding: tokio::sync::Notify,
}

const RACE_TEXT: &str = "Both dispatches miss preflight for this new content.";

impl brain_embed::Dispatcher for NativeFixtureEmbedder {
    fn embed<'a>(&'a self, text: &'a str) -> brain_embed::EmbedFuture<'a> {
        use std::sync::atomic::Ordering;
        self.calls.fetch_add(1, Ordering::Relaxed);
        Box::pin(async move {
            if text == "fixture provider refusal" {
                return Err(brain_embed::EmbedError::ProviderAuth {
                    provider: "fixture",
                });
            }
            if text == RACE_TEXT && !self.race_started.swap(true, Ordering::Relaxed) {
                self.embedding_paused.notify_one();
                self.resume_embedding.notified().await;
            }
            Ok(VECTOR)
        })
    }

    fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
        Box::pin(async move {
            let mut vectors = Vec::with_capacity(texts.len());
            for text in texts {
                vectors.push(self.embed(text).await?);
            }
            Ok(vectors)
        })
    }

    fn query_prefix(&self) -> &str {
        ""
    }

    fn fingerprint(&self) -> [u8; 16] {
        [0x62; 16]
    }

    fn max_concurrent_passes(&self) -> usize {
        2
    }
}

/// Spawn shard 0 sized for what [`Fixture`] creates: both namespace stores and
/// all three spaces stay resident at once, so a background worker holding one
/// never refuses a request in another.
pub fn spawn_fixture_shard(
    config: super::super::ShardSpawnConfig,
) -> Result<(super::super::ShardHandle, super::super::ShardJoiner), super::super::ShardError> {
    let active = *brain_core::bounds::active();
    let slot = brain_core::bounds::space_registry_bounds(&active, active.requests_per_shard);
    let bounds = brain_core::bounds::MachineBounds {
        open_namespace_stores_per_shard: FIXTURE_NAMESPACES,
        space_records_cache_share_bytes: FIXTURE_SPACES * slot.slot_charge_bytes(),
        ..active
    };
    super::super::spawn_shard_with_bounds(0, config, &bounds, None)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn exact_space_refuses_namespace_writes_that_skip_its_generation() {
    use super::super::{DispatchError, ShardSpawnConfig};
    use brain_embed::Dispatcher;
    use brain_ops::DispatchOutcome;
    use brain_protocol::{RequestBody, ResponseBody};
    use redb::{ReadableDatabase, ReadableTableMetadata};

    let fixture = Fixture::new();
    let caller = fixture.first_party_caller(fixture.first);
    let Fixture {
        _root: root,
        stores,
        keys,
        paths,
        first,
        ..
    } = fixture;
    drop(stores);
    let embedder = Arc::new(NativeFixtureEmbedder::default());
    let mut config = ShardSpawnConfig::new(root.path(), embedder.clone())
        .with_fixture_key_sources()
        .with_generation_custody(Some(keys))
        .with_fixture_extractor_drain_disabled();
    config.rerank.enabled = false;
    let (handle, joiner) = spawn_fixture_shard(config).unwrap();
    let encode = EncodeRequest {
        source_context: Some(source_context_at(81)),
        text: TEXT.into(),
        session_id: 9,
        txn_id: None,
        act_as: None,
        wait: WaitMode::Ack,
        allow_duplicates: false,
    };
    let DispatchOutcome::Single(ResponseBody::Encode(inserted)) = handle
        .dispatch_op(
            RequestBody::Encode(encode),
            caller.clone(),
            tracing::Span::none(),
        )
        .await
        .unwrap()
    else {
        panic!("expected exact ENCODE acknowledgment");
    };

    let refused = [(
        "ENCODE_VECTOR_DIRECT",
        RequestBody::EncodeVectorDirect(brain_protocol::EncodeVectorDirectRequest {
            source_context: None,
            text: "a vector written beside the generation".into(),
            vector: vec![0.5; brain_core::VECTOR_DIM],
            model_fingerprint: embedder.fingerprint(),
            session_id: 9,
            kind: brain_protocol::MemoryKindWire::Semantic,
            salience_hint: 0.5,
            edges: Vec::new(),
            txn_id: None,
            deduplicate: false,
            act_as: None,
        }),
    )];
    for (name, request) in refused {
        let outcome = handle
            .dispatch_op(request, caller.clone(), tracing::Span::none())
            .await;
        assert!(
            matches!(
                &outcome,
                Err(DispatchError::Op(OpError::ExactSpaceUnsupported(refusal)))
                    if refusal.operation() == name
                        && refusal.to_string().starts_with(name)
            ),
            "{name}: {outcome:?}"
        );
    }
    let generation_deletes = [
        (
            "SESSION_DELETE",
            RequestBody::SessionDelete(brain_protocol::SessionDeleteRequest {
                session_id: 9,
                hard: true,
                act_as: None,
            }),
        ),
        (
            "SPACE_DELETE",
            RequestBody::SpaceDelete(brain_protocol::SpaceDeleteRequest { act_as: None }),
        ),
    ];
    for (name, request) in generation_deletes {
        let outcome = handle
            .dispatch_op(request, caller.clone(), tracing::Span::none())
            .await;
        assert!(
            matches!(
                &outcome,
                Err(DispatchError::Op(OpError::Unauthorized(message)))
                    if message == "API key lacks permission: REGISTRY_DELETE"
            ),
            "{name} reaches the generation and needs FORGET: {outcome:?}"
        );
    }
    let DispatchOutcome::Single(ResponseBody::MemoryInspect(visible)) = handle
        .dispatch_op(
            RequestBody::MemoryInspect(MemoryInspectRequest {
                limit: None,
                cursors: Default::default(),
                trace: false,
                memory_id: inserted.memory_id,
                section_limit: None,
                as_of: None,
                include: Vec::new(),
                act_as: None,
            }),
            caller,
            tracing::Span::none(),
        )
        .await
        .unwrap()
    else {
        panic!("the space's memory outlives the refused deletes");
    };
    assert_eq!(visible.text, TEXT);
    drop(handle);
    tokio::task::spawn_blocking(move || joiner.join())
        .await
        .unwrap()
        .unwrap();

    let shard_root = root.path().join("0");
    let records = SpaceGenerationPaths::new(&shard_root, &paths, first).unwrap();
    let generation = redb::Database::open(records.records()).unwrap();
    let txn = generation.begin_read().unwrap();
    assert_eq!(
        txn.open_table(brain_metadata::tables::memory::MEMORIES_TABLE)
            .unwrap()
            .len()
            .unwrap(),
        1
    );
    let namespace = redb::Database::open(paths.metadata_db()).unwrap();
    let txn = namespace.begin_read().unwrap();
    let rows = match txn.open_table(brain_metadata::tables::memory::MEMORIES_TABLE) {
        Ok(table) => table.len().unwrap(),
        Err(redb::TableError::TableDoesNotExist(_)) => 0,
        Err(error) => panic!("{error}"),
    };
    assert_eq!(rows, 0, "no memory reaches the namespace store");
}

/// Memory requests require a space at the shard dispatch entry point.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn native_memory_routes_require_space() {
    use super::super::{DispatchError, ShardSpawnConfig};
    use brain_embed::Dispatcher;
    use brain_ops::{DispatchOutcome, ErrorCode};
    use brain_protocol::envelope::request::{
        ObservationInput, PlanBudget, PlanRequest, PlanState, ReasonRequest,
    };
    use brain_protocol::{RequestBody, ResponseBody};
    use redb::{ReadableDatabase, ReadableTableMetadata};

    let fixture = Fixture::new();
    let caller = fixture.first_party_caller(fixture.first);
    let routing_caller = |space_id| {
        use brain_metadata::api_keys::bits::{ADMIN, ENCODE, FORGET, RECALL};
        RequestCaller::from_scope(
            space_id,
            [7; 16],
            [8; 16],
            NAMESPACE.into(),
            ADMIN | ENCODE | FORGET | RECALL,
        )
    };
    let nil_caller = routing_caller(SpaceId::NIL);
    let exact_routing_caller = routing_caller(fixture.first.space());
    let Fixture {
        _root: root,
        stores,
        keys,
        paths,
        first,
        ..
    } = fixture;
    drop(stores);
    let embedder = Arc::new(NativeFixtureEmbedder::default());
    let model_fingerprint = embedder.fingerprint();
    let mut config = ShardSpawnConfig::new(root.path(), embedder)
        .with_fixture_key_sources()
        .with_generation_custody(Some(keys))
        .with_fixture_extractor_drain_disabled();
    config.rerank.enabled = false;
    let (handle, joiner) = spawn_fixture_shard(config).unwrap();
    let DispatchOutcome::Single(ResponseBody::Encode(inserted)) = handle
        .dispatch_op(
            RequestBody::Encode(EncodeRequest {
                source_context: Some(source_context_at(81)),
                text: TEXT.into(),
                session_id: 9,
                txn_id: None,
                act_as: None,
                wait: WaitMode::Ack,
                allow_duplicates: false,
            }),
            caller.clone(),
            tracing::Span::none(),
        )
        .await
        .unwrap()
    else {
        panic!("expected exact ENCODE acknowledgment");
    };

    let plan = RequestBody::Plan(PlanRequest {
        start: PlanState::ByMemoryId(inserted.memory_id),
        goal: PlanState::ByMemoryId(inserted.memory_id),
        budget: PlanBudget {
            max_steps: 4,
            max_wall_time_ms: 1_000,
            max_branches_explored: 8,
        },
        strategy_hint: None,
        session_filter: None,
        txn_id: None,
        trace: true,
        act_as: None,
    });
    let reasoning = [
        ("PLAN", plan),
        (
            "REASON",
            RequestBody::Reason(ReasonRequest {
                observation: ObservationInput::ByMemoryId(inserted.memory_id),
                depth: 1,
                confidence_threshold: 0.5,
                session_filter: None,
                max_inferences: 4,
                budget_wall_time_ms: 1_000,
                txn_id: None,
                trace: true,
                act_as: None,
            }),
        ),
    ];
    for (name, request) in reasoning.iter().cloned() {
        let DispatchOutcome::Stream(frames) = handle
            .dispatch_op(request, exact_routing_caller.clone(), tracing::Span::none())
            .await
            .unwrap()
        else {
            panic!("{name} must stream");
        };
        match frames.as_slice() {
            [ResponseBody::Plan(path), ResponseBody::Plan(terminal)] => {
                assert_eq!(path.steps[0].memory_id, inserted.memory_id);
                assert_eq!(path.steps[0].text, TEXT);
                assert!(!path.is_final);
                assert!(terminal.is_final);
                assert_eq!(
                    terminal.plan_status,
                    Some(brain_protocol::envelope::response::PlanStatus::GoalReached)
                );
            }
            [ResponseBody::Reason(step), ResponseBody::Reason(terminal)] => {
                assert_eq!(step.inferences[0].supporting_memories, [inserted.memory_id]);
                assert!(!step.is_final);
                assert!(terminal.is_final);
                assert_eq!(
                    terminal.reason_status,
                    Some(brain_protocol::envelope::response::ReasonStatus::Complete)
                );
                let trace = terminal.trace.as_ref().unwrap();
                assert_eq!(trace.base.candidates[0].text, TEXT);
            }
            _ => panic!("{name}: {frames:?}"),
        }
    }

    let refused = [
        (
            "QUERY_TRACE",
            RequestBody::QueryTrace(brain_protocol::QueryTraceRequest {
                query: brain_protocol::QueryRequest {
                    text: "café".into(),
                    entity_anchor: None,
                    kind_filter: Vec::new(),
                    predicate_filter: Vec::new(),
                    session_filter: None,
                    time_filter: None,
                    as_of_record_time_unix_nanos: None,
                    confidence_min: None,
                    include_tombstoned: false,
                    include_superseded: false,
                    limit: 10,
                    retrievers: brain_protocol::RetrieverSelectionWire::Auto,
                    fusion_config: None,
                },
                act_as: None,
            }),
        ),
        (
            "ADMIN_LIST_MERGE_PROPOSALS",
            RequestBody::AdminListMergeProposals(brain_protocol::AdminListMergeProposalsRequest {
                limit: 10,
            }),
        ),
        (
            "ADMIN_APPROVE_MERGE",
            RequestBody::AdminApproveMerge(brain_protocol::AdminApproveMergeRequest {
                proposal_id: [63; 16],
            }),
        ),
        (
            "ADMIN_REJECT_MERGE",
            RequestBody::AdminRejectMerge(brain_protocol::AdminRejectMergeRequest {
                proposal_id: [63; 16],
            }),
        ),
        (
            "ADMIN_LIST_PENDING_CONTRADICTIONS",
            RequestBody::AdminListPendingContradictions(
                brain_protocol::AdminListPendingContradictionsRequest { limit: 10 },
            ),
        ),
    ];
    for (name, request) in refused.iter().cloned() {
        let outcome = handle
            .dispatch_op(request, exact_routing_caller.clone(), tracing::Span::none())
            .await;
        assert!(
            matches!(
                &outcome,
                Err(DispatchError::Op(error @ OpError::ExactSpaceUnsupported(refusal)))
                    if refusal.operation() == name
                        && error.error_code() == ErrorCode::ExactSpaceUnsupported
            ),
            "{name}: {outcome:?}"
        );
    }

    let session_list = RequestBody::SessionList(brain_protocol::SessionListRequest {
        limit: brain_protocol::SESSION_LIST_MAX_LIMIT,
        cursor: Vec::new(),
        act_as: None,
    });
    let DispatchOutcome::Single(ResponseBody::SessionList(sessions)) = handle
        .dispatch_op(session_list.clone(), caller.clone(), tracing::Span::none())
        .await
        .unwrap()
    else {
        panic!("an exact space's SESSION_LIST answers its sessions");
    };
    assert_eq!(sessions.space_id, first.space().0.into_bytes());
    let listed: Vec<_> = sessions
        .sessions
        .iter()
        .map(|session| (session.session_id, session.memory_count))
        .collect();
    assert_eq!(
        listed,
        [(9, 1)],
        "the generation's session, not a refused one"
    );

    let additional = [
        ("SESSION_LIST", session_list),
        (
            "SESSION_CREATE",
            RequestBody::SessionCreate(brain_protocol::SessionCreateRequest {
                session_id: 9,
                title: None,
                act_as: None,
            }),
        ),
        (
            "SESSION_DELETE",
            RequestBody::SessionDelete(brain_protocol::SessionDeleteRequest {
                session_id: 9,
                hard: false,
                act_as: None,
            }),
        ),
        (
            "ENCODE_VECTOR_DIRECT",
            RequestBody::EncodeVectorDirect(brain_protocol::EncodeVectorDirectRequest {
                source_context: None,
                text: TEXT.into(),
                vector: vec![0.5; brain_core::VECTOR_DIM],
                model_fingerprint,
                session_id: 12,
                kind: brain_protocol::MemoryKindWire::Semantic,
                salience_hint: 0.5,
                edges: Vec::new(),
                txn_id: None,
                deduplicate: false,
                act_as: None,
            }),
        ),
        (
            "MATERIALIZE_PROCEDURAL",
            RequestBody::MaterializeProcedural(brain_protocol::MaterializeProceduralRequest {
                space_id: [0; 16],
                session_filter: None,
                top_k: 0,
                min_confidence: 0.0,
                categories: Vec::new(),
                act_as: None,
            }),
        ),
        (
            "SCHEMA_LIST",
            RequestBody::SchemaList(brain_protocol::SchemaListRequest {
                namespace: NAMESPACE.into(),
                limit: 10,
                cursor: Vec::new(),
                act_as: None,
            }),
        ),
        (
            "GET_CAPABILITIES",
            RequestBody::GetCapabilities(Default::default()),
        ),
        (
            "SUBSCRIBE",
            RequestBody::Subscribe(brain_protocol::SubscribeRequest {
                filter: brain_protocol::SubscriptionFilter {
                    session_filter: None,
                    kinds: None,
                    similar_to: None,
                    spaces: Some(vec![first.space().0.into_bytes()]),
                    memory_ids: None,
                },
                include_history: false,
                from_cursor: None,
                max_inflight: 1,
                act_as: None,
            }),
        ),
        (
            "UNSUBSCRIBE",
            RequestBody::Unsubscribe(brain_protocol::UnsubscribeRequest {
                target_stream_id: 1,
            }),
        ),
    ];
    for (name, request) in refused.into_iter().chain(reasoning).chain(additional) {
        let outcome = handle
            .dispatch_op(request, nil_caller.clone(), tracing::Span::none())
            .await;
        assert!(
            matches!(
                &outcome,
                Err(DispatchError::Op(error @ OpError::SpaceRequired))
                    if error.error_code() == ErrorCode::SpaceRequired
            ),
            "{name} with NIL space: {outcome:?}"
        );
    }

    drop(handle);
    tokio::task::spawn_blocking(move || joiner.join())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        metadata_session_rows(root.path()),
        0,
        "owner routes leave no namespace session row"
    );
    let namespace = redb::Database::open(paths.metadata_db()).unwrap();
    let txn = namespace.begin_read().unwrap();
    let memory_rows = match txn.open_table(brain_metadata::tables::memory::MEMORIES_TABLE) {
        Ok(table) => table.len().unwrap(),
        Err(redb::TableError::TableDoesNotExist(_)) => 0,
        Err(error) => panic!("{error}"),
    };
    assert_eq!(memory_rows, 0, "the namespace store has no memory rows");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn native_owner_materialize() {
    use super::super::{DispatchError, ShardSpawnConfig};
    use brain_ops::DispatchOutcome;
    use brain_protocol::{MaterializeProceduralRequest, RequestBody, ResponseBody};

    let fixture = Fixture::new();
    let caller = fixture.first_party_caller(fixture.first);
    let creator = fixture.caller(fixture.first, Some(SubjectId::from_bytes([9; 16])));
    let sibling = fixture.first_party_caller(fixture.sibling);
    let Fixture {
        _root: root,
        stores,
        keys,
        ..
    } = fixture;
    drop(stores);
    let embedder = Arc::new(NativeFixtureEmbedder::default());
    let mut config = ShardSpawnConfig::new(root.path(), embedder)
        .with_fixture_key_sources()
        .with_generation_custody(Some(keys))
        .with_fixture_extractor_drain_disabled();
    config.rerank.enabled = false;
    let (handle, joiner) = spawn_fixture_shard(config).unwrap();
    let mut schema_admin = caller.clone();
    schema_admin.permissions |= brain_metadata::api_keys::bits::SCHEMA_UPLOAD;
    let declared = handle
        .dispatch_op(
            RequestBody::SchemaUpload(brain_protocol::SchemaUploadRequest {
                schema_document: format!(
                    r#"namespace {NAMESPACE}
define entity_type Organization {{}}
define predicate conciseness {{ kind: Preference object: Value<text> }}
define predicate formatting {{ kind: Preference object: Value<text> }}
"#
                ),
                dry_run: false,
                act_as: None,
                scope: brain_protocol::SchemaScope::Space,
            }),
            schema_admin,
            tracing::Span::none(),
        )
        .await;
    assert!(
        matches!(&declared, Ok(DispatchOutcome::Single(ResponseBody::SchemaUpload(result))) if result.validation_errors.is_empty()),
        "{declared:?}"
    );
    let DispatchOutcome::Single(ResponseBody::Encode(inserted)) = handle
        .dispatch_op(
            RequestBody::Encode(EncodeRequest {
                source_context: Some(source_context_at(81)),
                text: TEXT.into(),
                session_id: 9,
                txn_id: None,
                act_as: None,
                wait: WaitMode::Ack,
                allow_duplicates: false,
            }),
            caller.clone(),
            tracing::Span::none(),
        )
        .await
        .unwrap()
    else {
        panic!("expected exact ENCODE acknowledgment");
    };

    // A behavior claim about one entity of the generation, materialized by
    // naming that entity as the subject.
    let DispatchOutcome::Single(ResponseBody::EntityTypeList(types)) = handle
        .dispatch_op(
            RequestBody::EntityTypeList(brain_protocol::EntityTypeListRequest {
                limit: brain_protocol::ENTITY_TYPE_LIST_MAX_LIMIT,
                cursor: Vec::new(),
                act_as: None,
            }),
            creator.clone(),
            tracing::Span::none(),
        )
        .await
        .unwrap()
    else {
        panic!("ENTITY_TYPE_LIST answers a type list");
    };
    let concept = types
        .items
        .iter()
        .find(|item| item.type_qname.ends_with(":Organization"))
        .unwrap()
        .entity_type_id;
    let DispatchOutcome::Single(ResponseBody::EntityCreate(behaving)) = handle
        .dispatch_op(
            RequestBody::EntityCreate(brain_protocol::EntityCreateRequest {
                entity_type_id: concept,
                canonical_name: "Assistant".into(),
                aliases: Vec::new(),
                attributes_blob: Vec::new(),
                session_id: 9,
                act_as: None,
            }),
            creator,
            tracing::Span::none(),
        )
        .await
        .unwrap()
    else {
        panic!("ENTITY_CREATE answers an entity id");
    };
    let request = MaterializeProceduralRequest {
        space_id: behaving.entity_id,
        session_filter: None,
        top_k: 0,
        min_confidence: 0.0,
        categories: Vec::new(),
        act_as: None,
    };
    let materialize = |request, caller| {
        handle.dispatch_op(
            RequestBody::MaterializeProcedural(request),
            caller,
            tracing::Span::none(),
        )
    };
    let response = |outcome| {
        let Ok(DispatchOutcome::Single(ResponseBody::MaterializeProcedural(block))) = outcome
        else {
            panic!("expected a procedural block: {outcome:?}");
        };
        block
    };

    let mut default_subject = request.clone();
    default_subject.space_id = [0; 16];
    let empty = response(materialize(default_subject, caller.clone()).await);
    assert_eq!(
        empty.system_block,
        "# Learned behaviors (procedural memory)\n\n(no procedural statements stored for this space yet)\n"
    );
    assert!(empty.statement_ids.is_empty());
    assert_eq!(empty.total_candidates, 0);
    assert!(!empty.trimmed_by_budget);

    let check_session_refusals = || async {
        for sessions in [vec![], vec![7], vec![7, 9], vec![7; 1025]] {
            let mut filtered = request.clone();
            filtered.session_filter = Some(sessions);
            let outcome = materialize(filtered, caller.clone()).await;
            assert!(
                matches!(&outcome, Err(DispatchError::Op(OpError::InvalidRequest(message)))
                    if message.contains("session_filter is unsupported")
                        && message.contains("evidence sessions belong to memories")
                        && message.contains("omit session_filter")),
                "{outcome:?}"
            );
        }
    };
    check_session_refusals().await;

    let mut ids = Vec::new();
    for (index, (predicate, text, confidence)) in [
        ("resident_fixture:conciseness", "be concise", 0.9),
        ("resident_fixture:formatting", "use bullets", 0.8),
        ("resident_fixture:jargon", "avoid jargon", 0.4),
    ]
    .into_iter()
    .enumerate()
    {
        let DispatchOutcome::Single(ResponseBody::StatementCreate(claim)) = handle
            .dispatch_op(
                RequestBody::StatementCreate(brain_protocol::StatementCreateRequest {
                    kind: brain_protocol::StatementKindWire::Preference,
                    subject: behaving.entity_id,
                    predicate: predicate.into(),
                    object: brain_protocol::StatementObjectWire::Value(
                        brain_protocol::StatementValueWire::Text(text.into()),
                    ),
                    confidence,
                    evidence: brain_protocol::EvidenceRefWire::Inline(vec![inserted
                        .memory_id
                        .to_be_bytes()]),
                    extractor_id: 0,
                    valid_from_unix_nanos: 0,
                    valid_to_unix_nanos: 0,
                    event_at_unix_nanos: 0,
                    schema_version: 0,
                    session_id: 9,
                    act_as: None,
                }),
                caller.clone().with_operation_key([index as u8 + 1; 16]),
                tracing::Span::none(),
            )
            .await
            .unwrap()
        else {
            panic!("STATEMENT_CREATE commits a claim of the generation");
        };
        ids.push(claim.statement_id);
    }
    check_session_refusals().await;

    let all = response(materialize(request.clone(), caller.clone()).await);
    assert_eq!(all.statement_ids, ids);
    assert_eq!(all.total_candidates, 3);
    assert!(!all.trimmed_by_budget);
    for rendered in [
        "be concise (0.90)",
        "use bullets (0.80)",
        "avoid jargon (0.40)",
    ] {
        assert!(all.system_block.contains(rendered), "{all:?}");
    }

    let mut capped = request.clone();
    capped.min_confidence = 0.5;
    capped.top_k = 1;
    let capped = response(materialize(capped, caller.clone()).await);
    assert_eq!(capped.statement_ids, [ids[0]]);
    assert_eq!(capped.total_candidates, 2);
    assert!(capped.trimmed_by_budget);
    assert!(capped.system_block.contains("trimmed from 2"));

    let mut category = request.clone();
    category.categories = vec!["formatting".into()];
    let category = response(materialize(category, caller.clone()).await);
    assert_eq!(category.statement_ids, [ids[1]]);
    assert_eq!(category.total_candidates, 1);
    assert!(!category.trimmed_by_budget);

    let mut open_category = request.clone();
    open_category.categories = vec!["resident_fixture:jargon".into()];
    let open_category = response(materialize(open_category, caller.clone()).await);
    assert_eq!(open_category.statement_ids, [ids[2]]);
    assert_eq!(open_category.total_candidates, 1);
    assert!(open_category.system_block.contains("avoid jargon (0.40)"));

    let foreign = response(materialize(request.clone(), sibling).await);
    assert!(foreign.statement_ids.is_empty());
    assert_eq!(foreign.total_candidates, 0);

    let mut oversized = request;
    oversized.top_k = 101;
    let outcome = materialize(oversized, caller).await;
    assert!(
        matches!(&outcome, Err(DispatchError::Op(OpError::InvalidRequest(message)))
            if message.contains("top_k")),
        "{outcome:?}"
    );

    drop(handle);
    tokio::task::spawn_blocking(move || joiner.join())
        .await
        .unwrap()
        .unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn native_owner_session() {
    use super::super::ShardSpawnConfig;
    use brain_metadata::api_keys::bits::{ENCODE, FORGET, RECALL};
    use brain_ops::DispatchOutcome;
    use brain_protocol::{RequestBody, ResponseBody};

    let Fixture {
        _root: root,
        stores,
        keys,
        first,
        ..
    } = Fixture::new();
    drop(stores);
    let caller = RequestCaller::from_scope(
        first.space(),
        [7; 16],
        [8; 16],
        NAMESPACE.into(),
        ENCODE | FORGET | RECALL,
    )
    .delegated(Some(brain_core::SubjectId::from_bytes([8; 16])));
    let mut config = ShardSpawnConfig::new(root.path(), Arc::new(NativeFixtureEmbedder::default()))
        .with_fixture_key_sources()
        .with_generation_custody(Some(keys))
        .with_fixture_extractor_drain_disabled();
    config.rerank.enabled = false;
    let (handle, joiner) = spawn_fixture_shard(config).unwrap();
    let dispatch = |request| handle.dispatch_op(request, caller.clone(), tracing::Span::none());
    let dispatch_keyed = |request, key| {
        handle.dispatch_operation(
            request,
            caller.clone(),
            tracing::Span::none(),
            brain_protocol::envelope::RequestEnvelope {
                idempotency_key: Some(key),
                ..Default::default()
            },
            brain_telemetry::StageClock::start(),
            None,
        )
    };

    let create = |title: &str| {
        RequestBody::SessionCreate(brain_protocol::SessionCreateRequest {
            session_id: 11,
            title: Some(title.into()),
            act_as: None,
        })
    };
    for (id, title, expected) in [
        ([71; 16], "created", true),
        ([71; 16], "created", false),
        ([72; 16], "ignored", false),
    ] {
        let DispatchOutcome::Single(ResponseBody::SessionCreate(created)) =
            dispatch_keyed(create(title), id)
                .await
                .unwrap()
                .result
                .unwrap()
        else {
            panic!("expected the exact-space session create acknowledgment");
        };
        assert_eq!(created.space_id, <[u8; 16]>::from(first.space()));
        assert_eq!(created.session_id, 11);
        assert_eq!(created.created, expected);
        assert_eq!(created.memory_count, 0);
        assert!(created.created_at_unix_nanos > 0);
        assert_eq!(
            created.created_at_unix_nanos,
            created.last_active_unix_nanos
        );
    }

    let encoded = dispatch(RequestBody::Encode(EncodeRequest {
        source_context: Some(source_context_at(81)),
        text: TEXT.into(),
        session_id: 9,
        txn_id: None,
        act_as: None,
        wait: WaitMode::Ack,
        allow_duplicates: false,
    }))
    .await
    .unwrap();
    assert!(matches!(
        encoded,
        DispatchOutcome::Single(ResponseBody::Encode(_))
    ));

    let DispatchOutcome::Single(ResponseBody::SessionList(listed)) = dispatch(
        RequestBody::SessionList(brain_protocol::SessionListRequest {
            limit: brain_protocol::SESSION_LIST_MAX_LIMIT,
            cursor: Vec::new(),
            act_as: None,
        }),
    )
    .await
    .unwrap() else {
        panic!("expected the exact-space session list");
    };
    assert_eq!(listed.space_id, first.space().0.into_bytes());
    assert_eq!(listed.sessions.len(), 2);
    let implicit = listed
        .sessions
        .iter()
        .find(|row| row.session_id == 9)
        .unwrap();
    assert_eq!(implicit.memory_count, 1);
    let explicit = listed
        .sessions
        .iter()
        .find(|row| row.session_id == 11)
        .unwrap();
    assert_eq!(explicit.title.as_deref(), Some("created"));

    let refused_delete = dispatch_keyed(
        RequestBody::SessionDelete(brain_protocol::SessionDeleteRequest {
            session_id: 0,
            hard: false,
            act_as: None,
        }),
        [74; 16],
    )
    .await
    .unwrap();
    assert!(matches!(
        refused_delete.result,
        Err(super::super::DispatchError::Op(OpError::InvalidRequest(_)))
    ));

    for (request_id, forgotten) in [([74; 16], 1), ([74; 16], 1), ([75; 16], 0)] {
        let DispatchOutcome::Single(ResponseBody::SessionDelete(deleted)) = dispatch_keyed(
            RequestBody::SessionDelete(brain_protocol::SessionDeleteRequest {
                session_id: 9,
                hard: false,
                act_as: None,
            }),
            request_id,
        )
        .await
        .unwrap()
        .result
        .unwrap() else {
            panic!("expected the exact-space session delete acknowledgment");
        };
        assert_eq!(deleted.space_id, first.space().0.into_bytes());
        assert_eq!(deleted.session_id, 9);
        assert_eq!(deleted.existed, forgotten > 0);
        assert_eq!(deleted.memories_forgotten, forgotten);
    }

    for (session_id, expected) in [(11, true), (11, false)] {
        let DispatchOutcome::Single(ResponseBody::SessionDelete(deleted)) = handle
            .dispatch_op(
                RequestBody::SessionDelete(brain_protocol::SessionDeleteRequest {
                    session_id,
                    hard: false,
                    act_as: None,
                }),
                caller
                    .clone()
                    .with_operation_key(*uuid::Uuid::now_v7().as_bytes()),
                tracing::Span::none(),
            )
            .await
            .unwrap()
        else {
            panic!("expected a session delete acknowledgment");
        };
        assert_eq!(deleted.existed, expected);
        assert_eq!(deleted.memories_forgotten, 0);
    }
    let DispatchOutcome::Single(ResponseBody::SessionList(after)) = dispatch(
        RequestBody::SessionList(brain_protocol::SessionListRequest {
            limit: brain_protocol::SESSION_LIST_MAX_LIMIT,
            cursor: Vec::new(),
            act_as: None,
        }),
    )
    .await
    .unwrap() else {
        panic!("expected a session list");
    };
    assert!(after.sessions.is_empty());
    let DispatchOutcome::Single(ResponseBody::SessionCreate(retry)) =
        dispatch_keyed(create("created"), [71; 16])
            .await
            .unwrap()
            .result
            .unwrap()
    else {
        panic!("expected a session create acknowledgment");
    };
    assert!(!retry.created);

    drop(handle);
    tokio::task::spawn_blocking(move || joiner.join())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(metadata_session_rows(root.path()), 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn space_delete_removes_sessions() {
    use super::super::{DispatchError, ShardSpawnConfig};
    use brain_ops::DispatchOutcome;
    use brain_protocol::{RequestBody, ResponseBody};

    let Fixture {
        _root: root,
        paths,
        stores,
        keys,
        first,
        ..
    } = Fixture::new();
    drop(stores);
    let records = SpaceGenerationPaths::new(&root.path().join("0"), &paths, first)
        .unwrap()
        .records();
    let caller = RequestCaller::from_scope(
        first.space(),
        [7; 16],
        [8; 16],
        NAMESPACE.into(),
        brain_metadata::api_keys::bits::FULL,
    );
    let mut config = ShardSpawnConfig::new(root.path(), Arc::new(NativeFixtureEmbedder::default()))
        .with_fixture_key_sources()
        .with_generation_custody(Some(keys))
        .with_fixture_extractor_drain_disabled();
    config.rerank.enabled = false;
    let (handle, joiner) = spawn_fixture_shard(config).unwrap();
    let dispatch = |request| handle.dispatch_op(request, caller.clone(), tracing::Span::none());
    let created = dispatch(RequestBody::SessionCreate(
        brain_protocol::SessionCreateRequest {
            session_id: 14,
            title: Some("retiring".into()),
            act_as: None,
        },
    ))
    .await
    .unwrap();
    assert!(matches!(
        created,
        DispatchOutcome::Single(ResponseBody::SessionCreate(response)) if response.created
    ));
    let list = || {
        RequestBody::SessionList(brain_protocol::SessionListRequest {
            limit: brain_protocol::SESSION_LIST_MAX_LIMIT,
            cursor: Vec::new(),
            act_as: None,
        })
    };
    let before = dispatch(list()).await.unwrap();
    assert!(matches!(
        before,
        DispatchOutcome::Single(ResponseBody::SessionList(rows)) if rows.sessions.len() == 1
    ));

    let deleted = dispatch(RequestBody::SpaceDelete(
        brain_protocol::SpaceDeleteRequest { act_as: None },
    ))
    .await
    .unwrap();
    assert!(matches!(
        deleted,
        DispatchOutcome::Single(ResponseBody::SpaceDelete(response)) if response.existed
    ));
    assert!(matches!(
        dispatch(list()).await,
        Err(DispatchError::Op(OpError::NotFound { what: "space", .. }))
    ));
    drop(handle);
    tokio::task::spawn_blocking(move || joiner.join())
        .await
        .unwrap()
        .unwrap();
    assert!(!records.exists());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn txn_committed_encode_is_found_by_a_later_plain_encode() {
    use super::super::ShardSpawnConfig;
    use brain_core::nodes::source_context::SourceIdentity;
    use brain_ops::DispatchOutcome;
    use brain_protocol::{RequestBody, ResponseBody, TxnBeginRequest, TxnCommitRequest};
    use redb::{ReadableDatabase, ReadableTableMetadata};

    let fixture = Fixture::new();
    let caller = fixture
        .first_party_caller(fixture.first)
        .with_session_id([0xA0; 16]);
    let Fixture {
        _root: root,
        stores,
        keys,
        paths,
        first,
        ..
    } = fixture;
    drop(stores);

    let mut config = ShardSpawnConfig::new(root.path(), Arc::new(NativeFixtureEmbedder::default()))
        .with_fixture_key_sources()
        .with_generation_custody(Some(keys))
        .with_fixture_extractor_drain_disabled();
    config.rerank.enabled = false;
    let (handle, joiner) = spawn_fixture_shard(config).unwrap();
    let dispatch = |request, key| {
        handle.dispatch_op(
            request,
            caller.clone().with_operation_key(key),
            tracing::Span::none(),
        )
    };

    let txn_id = [0xA1; 16];
    dispatch(
        RequestBody::TxnBegin(TxnBeginRequest {
            txn_id,
            timeout_seconds: 30,
            act_as: None,
        }),
        [0xA2; 16],
    )
    .await
    .unwrap();

    let mut source_context = source_context_at(81);
    source_context.creator = Some(SourceIdentity::new("Mira Cole".into()).unwrap());
    let mut request = EncodeRequest {
        source_context: Some(source_context),
        text: TEXT.into(),
        session_id: 9,
        txn_id: Some(txn_id),
        act_as: None,
        wait: WaitMode::Ack,
        allow_duplicates: false,
    };
    let DispatchOutcome::Single(ResponseBody::Encode(buffered)) =
        dispatch(RequestBody::Encode(request.clone()), [0xA3; 16])
            .await
            .unwrap()
    else {
        panic!("expected the buffered ENCODE receipt");
    };

    let committed = dispatch(
        RequestBody::TxnCommit(TxnCommitRequest {
            txn_id,
            act_as: None,
        }),
        [0xA4; 16],
    )
    .await
    .unwrap();
    assert!(matches!(
        committed,
        DispatchOutcome::Single(ResponseBody::TxnCommit(response))
            if response.operations_applied == 1
    ));

    request.txn_id = None;
    let DispatchOutcome::Single(ResponseBody::Encode(duplicate)) =
        dispatch(RequestBody::Encode(request), [0xA5; 16])
            .await
            .unwrap()
    else {
        panic!("expected the plain ENCODE receipt");
    };

    drop(handle);
    tokio::task::spawn_blocking(move || joiner.join())
        .await
        .unwrap()
        .unwrap();
    let records = SpaceGenerationPaths::new(&root.path().join("0"), &paths, first).unwrap();
    let db = redb::Database::open(records.records()).unwrap();
    let txn = db.begin_read().unwrap();
    let memories = txn
        .open_table(brain_metadata::tables::memory::MEMORIES_TABLE)
        .unwrap();
    assert!(duplicate.was_deduplicated, "expected a content dedup hit");
    assert_eq!(duplicate.memory_id, buffered.memory_id);
    assert_eq!(memories.len().unwrap(), 1);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn native_scoped_encode_dispatch_ack_uses_published_generation_and_real_wal() {
    use super::super::{DispatchError, ShardSpawnConfig};
    use brain_embed::Dispatcher;
    use brain_ops::DispatchOutcome;
    use brain_protocol::{RequestBody, ResponseBody, StageKind};
    use redb::{ReadableDatabase, ReadableTableMetadata};
    use std::sync::atomic::Ordering;

    let fixture = Fixture::new();
    let caller = fixture.first_party_caller(fixture.first);
    let sibling_caller = fixture.first_party_caller(fixture.sibling);
    let Fixture {
        _root: root,
        stores,
        keys,
        namespace,
        paths,
        first,
        sibling,
        ..
    } = fixture;
    drop(stores);

    let embedder = Arc::new(NativeFixtureEmbedder::default());
    let mut config = ShardSpawnConfig::new(root.path(), embedder.clone())
        .with_fixture_key_sources()
        .with_generation_custody(Some(keys))
        .with_fixture_extractor_drain_disabled();
    config.rerank.enabled = false;
    let (handle, joiner) = spawn_fixture_shard(config).unwrap();
    let embeds_at_boot = embedder.calls.load(Ordering::Relaxed);
    let mut schema_admin = caller.clone();
    schema_admin.permissions |= brain_metadata::api_keys::bits::SCHEMA_UPLOAD;
    let declared = handle
        .dispatch_op(
            RequestBody::SchemaUpload(brain_protocol::SchemaUploadRequest {
                schema_document: format!(
                    "namespace {NAMESPACE}\ndefine entity_type LogbookEntry {{}}\n"
                ),
                dry_run: false,
                act_as: None,
                scope: brain_protocol::SchemaScope::Space,
            }),
            schema_admin,
            tracing::Span::none(),
        )
        .await;
    assert!(
        matches!(declared, Ok(DispatchOutcome::Single(ResponseBody::SchemaUpload(ref r))) if r.schema_version == 1),
        "{declared:?}"
    );
    let request = EncodeRequest {
        source_context: Some(source_context_at(81)),
        text: TEXT.into(),
        session_id: 9,
        txn_id: None,
        act_as: None,
        wait: WaitMode::Ack,
        allow_duplicates: false,
    };
    let dispatch = |request: EncodeRequest, caller: RequestCaller, key| {
        let handle = handle.clone();
        async move {
            handle
                .dispatch_op(
                    RequestBody::Encode(request),
                    caller.with_operation_key(key),
                    tracing::Span::none(),
                )
                .await
        }
    };
    let mut forbidden = caller.clone();
    forbidden.namespace = FOREIGN_NAMESPACE.into();
    assert!(dispatch(request.clone(), forbidden, [40; 16])
        .await
        .is_err());
    let mut txn = request.clone();
    // A transaction id never begun is refused before anything is embedded
    // or buffered.
    txn.txn_id = Some([11; 16]);
    assert!(matches!(
        dispatch(txn, caller.clone(), [40; 16]).await,
        Err(DispatchError::Op(OpError::TxnNotFound))
    ));
    let mut derived = request.clone();
    derived.txn_id = Some([11; 16]);
    derived.wait = WaitMode::Derived;
    assert!(matches!(
        dispatch(derived, caller.clone(), [40; 16]).await,
        Err(DispatchError::Op(OpError::InvalidRequest(_)))
    ));
    assert_eq!(embedder.calls.load(Ordering::Relaxed), embeds_at_boot);

    // A provider refusal does not fail the write: the ack follows the
    // durable record, and the embedding after it fails on its own.
    let mut failed = request.clone();
    failed.text = "fixture provider refusal".into();
    let DispatchOutcome::Single(ResponseBody::Encode(refused)) =
        dispatch(failed, caller.clone(), [41; 16]).await.unwrap()
    else {
        panic!("expected the write to be acknowledged before its embedding");
    };
    assert!(refused.lsn > 0);
    assert_eq!(refused.pending_stages.first(), Some(&StageKind::Embedding));

    let DispatchOutcome::Single(ResponseBody::Encode(inserted)) =
        dispatch(request.clone(), caller.clone(), [40; 16])
            .await
            .unwrap()
    else {
        panic!("expected exact ENCODE acknowledgment");
    };
    assert!(inserted.lsn > 0);
    assert_eq!(inserted.space_id, <[u8; 16]>::from(first.space()));
    assert_eq!(inserted.session_id, request.session_id);
    assert_eq!(inserted.embedding_model_fp, embedder.fingerprint());
    assert!(inserted.has_active_schema);
    assert_eq!(
        inserted.pending_stages,
        [
            StageKind::Embedding,
            StageKind::AutoEdge,
            StageKind::TemporalEdge,
            StageKind::Extractor
        ]
    );
    assert!(!inserted.was_deduplicated);
    assert!(inserted.trace.is_none());
    let DispatchOutcome::Single(ResponseBody::Encode(repeated)) =
        dispatch(request.clone(), caller.clone(), [40; 16])
            .await
            .unwrap()
    else {
        panic!("expected original ENCODE acknowledgment");
    };
    // A repeat keeps the committed facts and lists only the stages still
    // outstanding; extraction is never drained here, so it stays pending.
    assert_eq!(
        brain_protocol::envelope::response::EncodeResponse {
            pending_stages: inserted.pending_stages.clone(),
            processing_lag: inserted.processing_lag,
            ..repeated.clone()
        },
        inserted
    );
    assert!(repeated
        .pending_stages
        .iter()
        .all(|stage| inserted.pending_stages.contains(stage)));
    assert!(repeated.pending_stages.contains(&StageKind::Extractor));
    let mut conflict = request.clone();
    conflict.source_context = Some(source_context_at(82));
    assert!(matches!(
        dispatch(conflict, caller.clone(), [40; 16]).await,
        Err(DispatchError::Op(OpError::Conflict(_)))
    ));
    let duplicate = request.clone();
    let DispatchOutcome::Single(ResponseBody::Encode(hit)) =
        dispatch(duplicate, caller.clone(), [42; 16]).await.unwrap()
    else {
        panic!("expected content-hit acknowledgment");
    };
    assert_eq!(hit.memory_id, inserted.memory_id);
    assert!(hit.was_deduplicated);
    assert_eq!(hit.lsn, 0);
    // A content hit lists the matched memory's stages still outstanding;
    // extraction is never drained here, so it stays pending.
    assert!(hit
        .pending_stages
        .iter()
        .all(|stage| inserted.pending_stages.contains(stage)));
    assert!(hit.pending_stages.contains(&StageKind::Extractor));
    assert!(hit.has_active_schema);

    // Two concurrent writes of the same new content: one inserts, the other
    // binds to the memory it inserted.
    embedder.race_started.store(true, Ordering::Relaxed);
    let mut first_race = request.clone();
    first_race.text = RACE_TEXT.into();
    let second_race = first_race.clone();
    let outcomes = tokio::time::timeout(std::time::Duration::from_secs(10), async {
        tokio::join!(
            dispatch(first_race, caller.clone(), [43; 16]),
            dispatch(second_race, caller.clone(), [44; 16])
        )
    })
    .await
    .expect("both ENCODE requests must settle");
    let race_ack = |outcome: Result<DispatchOutcome, DispatchError>| match outcome {
        Ok(DispatchOutcome::Single(ResponseBody::Encode(ack))) => ack,
        other => panic!("expected acknowledgment for the concurrent write: {other:?}"),
    };
    let (first_ack, second_ack) = (race_ack(outcomes.0), race_ack(outcomes.1));
    let (race_insert, race_hit, insert_key, hit_key) = if first_ack.was_deduplicated {
        (second_ack, first_ack, [44; 16], [43; 16])
    } else {
        (first_ack, second_ack, [43; 16], [44; 16])
    };
    assert!(race_insert.lsn > inserted.lsn);
    assert!(!race_insert.was_deduplicated);
    assert_eq!(race_hit.lsn, 0);
    assert!(race_hit.was_deduplicated);
    assert_eq!(race_hit.memory_id, race_insert.memory_id);

    let inspect = RequestBody::MemoryInspect(MemoryInspectRequest {
        limit: None,
        cursors: Default::default(),
        trace: false,
        memory_id: inserted.memory_id,
        section_limit: None,
        as_of: None,
        include: Vec::new(),
        act_as: None,
    });
    let DispatchOutcome::Single(ResponseBody::MemoryInspect(visible)) = handle
        .dispatch_op(inspect.clone(), caller, tracing::Span::none())
        .await
        .unwrap()
    else {
        panic!("expected exact memory read");
    };
    assert_eq!(visible.text, TEXT);
    assert!(matches!(
        handle
            .dispatch_op(inspect, sibling_caller, tracing::Span::none())
            .await,
        Err(DispatchError::Op(OpError::NotFound { what: "memory", .. }))
    ));
    drop(handle);
    tokio::task::spawn_blocking(move || joiner.join())
        .await
        .unwrap()
        .unwrap();

    let shard_root = root.path().join("0");
    for (identity, count) in [(first, 3), (sibling, 0)] {
        let records = SpaceGenerationPaths::new(&shard_root, &paths, identity).unwrap();
        let db = redb::Database::open(records.records()).unwrap();
        let txn = db.begin_read().unwrap();
        assert_eq!(
            txn.open_table(brain_metadata::tables::memory::MEMORIES_TABLE)
                .unwrap()
                .len()
                .unwrap(),
            count
        );
        for (request_id, expected) in [
            ([40; 16], Some((inserted.lsn, inserted.memory_id))),
            ([42; 16], Some((0, inserted.memory_id))),
            ([41; 16], Some((refused.lsn, refused.memory_id))),
            (hit_key, Some((0, race_insert.memory_id))),
            (insert_key, Some((race_insert.lsn, race_insert.memory_id))),
        ] {
            let receipt = brain_metadata::read_space_encode_receipt(
                &txn,
                identity,
                namespace,
                RequestId::from(request_id),
            )
            .unwrap();
            if let Some((expected_lsn, expected_memory)) = expected.filter(|_| identity == first) {
                let receipt = receipt.unwrap();
                assert_eq!(receipt.lsn().raw(), expected_lsn);
                assert_eq!(receipt.memory_id().raw(), expected_memory);
                assert!(receipt.has_active_schema());
            } else {
                assert!(receipt.is_none());
            }
        }
    }
    let control = MetadataDb::open(paths.metadata_db()).unwrap();
    let txn = control.read_txn().unwrap();
    assert_eq!(
        txn.open_table(brain_metadata::tables::memory::MEMORIES_TABLE)
            .unwrap()
            .len()
            .unwrap(),
        0
    );
}

#[test]
fn effective_memory_subject_commits_knowledge_writes_with_only_a_space_key() {
    let fixture = Fixture::new();
    run_on_shard(move || async move {
        let (owner, drain) = fixture.owner();
        let first = fixture.first_party_caller(fixture.knowledge);
        let delegated = fixture.caller(fixture.knowledge, Some(SubjectId::from_bytes([9; 16])));
        let callers = [(1, first), (2, delegated)];
        for (slot, caller) in &callers {
            let request = RequestId::from([*slot as u8; 16]);
            let intent = fixture.intent(fixture.knowledge, caller, *slot, request, 15);
            let task = glommio::spawn_local(owner.clone().persist_encode(caller.clone(), intent));
            let message = drain.recv_async().await.unwrap();
            expect_payload(&message, fixture.knowledge);
            let payload = SpaceEncodePayload::decode(&message.records[0].payload).unwrap();
            let body = payload
                .body_for(fixture.knowledge, fixture.namespace)
                .unwrap();
            assert_eq!(body.subject, None);
            assert_eq!(body.tier, caller.trust_tier() as u8);
            deliver(message, &owner, Lsn(*slot));
            assert_eq!(task.await.unwrap().memory_id(), fixture.memory(*slot));
        }
        owner.close().await;

        let candidates = callers.clone().map(|(slot, caller)| {
            (
                fixture.memory(slot),
                caller.mention_subject().unwrap(),
                caller.trust_tier(),
            )
        });
        fixture.stored(fixture.knowledge, |operation, keys, binding| {
            let payload_key = keys.replay_payload_key(binding, None).unwrap();
            for (id, actor, tier) in candidates {
                assert!(keys.replay_payload_key(binding, Some(actor)).is_err());
                let (row, text, vector) = operation
                    .memory_content_get(id, &payload_key)
                    .unwrap()
                    .unwrap();
                assert_eq!(row.subject(), None);
                assert_eq!(row.tier().unwrap(), tier);
                assert_eq!(text.as_deref(), Some(TEXT));
                assert_eq!(vector, Some(VECTOR));
            }
        });

        let (reopened, drain) = fixture.owner();
        for (slot, caller) in callers {
            let inspected = reopened
                .clone()
                .inspect(
                    caller,
                    MemoryInspectRequest {
                        limit: None,
                        cursors: Default::default(),
                        trace: false,
                        memory_id: fixture.memory(slot).raw(),
                        section_limit: None,
                        as_of: None,
                        include: vec![brain_protocol::ops::memory::MemoryInspectInclude::Vector],
                        act_as: None,
                    },
                )
                .await
                .unwrap();
            assert_eq!(inspected.memory_id, fixture.memory(slot).raw());
            assert_eq!(inspected.text, TEXT);
            assert_eq!(inspected.artifact.vector, VECTOR.to_vec());
        }
        assert!(drain.try_recv().is_err());
        reopened.close().await;
    });
}

#[test]
fn never_created_space_is_refused_as_an_invalid_argument_not_as_retryable_storage() {
    let fixture = Fixture::new();
    run_on_shard(move || async move {
        let (owner, drain) = fixture.owner();
        let never_created = RequestCaller::from_scope(
            SpaceId::from([9; 16]),
            [7; 16],
            [8; 16],
            NAMESPACE.into(),
            brain_metadata::api_keys::bits::ENCODE | brain_metadata::api_keys::bits::RECALL,
        );
        let list = brain_ops::NativeSpaceRead::prepare(
            &never_created,
            brain_protocol::envelope::request::RequestBody::EntityTypeList(
                brain_protocol::EntityTypeListRequest {
                    limit: brain_protocol::ENTITY_TYPE_LIST_MAX_LIMIT,
                    cursor: Vec::new(),
                    act_as: None,
                },
            ),
        )
        .unwrap();
        let errors = [
            owner
                .clone()
                .inspect(
                    never_created.clone(),
                    MemoryInspectRequest {
                        limit: None,
                        cursors: Default::default(),
                        trace: false,
                        memory_id: fixture.memory(1).raw(),
                        section_limit: None,
                        as_of: None,
                        include: Vec::new(),
                        act_as: None,
                    },
                )
                .await
                .map(drop)
                .unwrap_err(),
            owner
                .clone()
                .read_space(never_created, list)
                .await
                .map(drop)
                .unwrap_err(),
        ];
        for error in errors {
            assert!(
                matches!(&error, OpError::NotFound { what: "space", .. }),
                "{error:?}"
            );
            assert_eq!(
                error.error_code(),
                brain_ops::error::ErrorCode::InvalidRequest
            );
            assert_eq!(
                error.to_string(),
                "space not found: this space was never created; create it with SPACE_CREATE first"
            );
        }
        assert!(matches!(drain.try_recv(), Err(flume::TryRecvError::Empty)));
        owner.close().await;
    });
}

#[test]
fn only_a_missing_placement_is_refused_as_a_space_that_was_never_created() {
    use brain_metadata::ActiveSpaceSelectionError as Selection;
    assert!(matches!(
        selection_failure(Selection::MissingPlacement),
        OpError::NotFound { what: "space", .. }
    ));
    for retryable in [
        Selection::PendingPlacement,
        Selection::ControlLocatorMismatch,
        Selection::KeyAbsent,
    ] {
        let expected = retryable.to_string();
        assert!(matches!(
            selection_failure(retryable),
            OpError::NamespaceStorageUnavailable { detail } if detail == expected
        ));
    }
}

#[test]
fn memories_reextract_owner() {
    use brain_metadata::{HistoryChange, HistoryRetention, HistorySnapshot};
    use brain_protocol::error::MemoryLifecycleReason;
    use brain_protocol::ReextractOutcome;
    use brain_workers::workers::DerivationMemberOutcome;
    use tracing::Instrument;

    run_on_shard(|| async {
        let mut harness = TxnForgetHarness::new();
        let seeds = (1..=10)
            .map(|slot| harness.encode(slot, slot as u8))
            .collect();
        harness.commit_applied(1, seeds, vec![]).await;
        let forgotten = harness.forget(2, 11);
        harness.commit_applied(2, vec![], vec![forgotten]).await;

        let fixture = &harness.fixture;
        let owner = &harness.owner;
        let caller = &harness.caller;
        let keyed = |key: u8| caller.clone().with_operation_key([key; 16]);
        let target = derivation::target(fixture, fixture.first);
        let memory_id = fixture.memory(1);
        let input = queued_input(owner, target, memory_id).await;
        let failed = glommio::spawn_local(
            owner
                .clone()
                .commit_derivations(
                    target,
                    vec![failed_member(&input)],
                    brain_workers::workers::CommitGate::default(),
                )
                .in_current_span(),
        );
        deliver(harness.drain.recv_async().await.unwrap(), owner, Lsn(3));
        assert!(matches!(
            failed.await.unwrap().as_slice(),
            [DerivationMemberOutcome::Committed(_)]
        ));

        let retry = owner.clone().reextract_for_caller(keyed(0x31), memory_id);
        tokio::pin!(retry);
        let message = tokio::select! {
            answer = &mut retry => panic!("retry answered before WAL: {answer:?}"),
            message = harness.drain.recv_async() => message.unwrap(),
        };
        let [record] = message.records.as_slice() else {
            panic!("re-extract writes one WAL record");
        };
        assert_eq!(record.kind, WalRecordKind::SpaceTransaction);
        std::future::poll_fn(|cx| {
            assert!(retry.as_mut().poll(cx).is_pending());
            std::task::Poll::Ready(())
        })
        .await;
        deliver(message, owner, Lsn(4));
        let queued = retry.await.unwrap();
        assert_eq!(queued.memory_id, u128::from(memory_id));
        assert_eq!(queued.outcome, ReextractOutcome::Queued);
        assert_eq!(queued.write_lsn, 4);
        assert_eq!(
            owner
                .clone()
                .reextract_for_caller(keyed(0x31), memory_id)
                .await
                .unwrap(),
            queued
        );
        assert!(matches!(
            harness.drain.try_recv(),
            Err(flume::TryRecvError::Empty)
        ));
        let inputs = owner
            .clone()
            .derivation_inputs(target, NonZeroUsize::new(10).unwrap())
            .await
            .unwrap();
        assert!(inputs.iter().any(|input| input.memory_id() == memory_id));

        let input = queued_input(owner, target, memory_id).await;
        let settle = glommio::spawn_local(
            owner
                .clone()
                .commit_derivations(
                    target,
                    vec![empty_member(&input)],
                    brain_workers::workers::CommitGate::default(),
                )
                .in_current_span(),
        );
        deliver(harness.drain.recv_async().await.unwrap(), owner, Lsn(5));
        assert!(matches!(
            settle.await.unwrap().as_slice(),
            [DerivationMemberOutcome::Committed(_)]
        ));

        let extract = owner.clone().reextract_for_caller(keyed(0x32), memory_id);
        tokio::pin!(extract);
        let message = tokio::select! {
            answer = &mut extract => panic!("keyed no-op answered before WAL: {answer:?}"),
            message = harness.drain.recv_async() => message.unwrap(),
        };
        let [record] = message.records.as_slice() else {
            panic!("an already-extracted re-extract writes only its receipt");
        };
        assert_eq!(record.kind, WalRecordKind::SpaceTransaction);
        deliver(message, owner, Lsn(6));
        let extracted = extract.await.unwrap();
        assert_eq!(extracted.memory_id, u128::from(memory_id));
        assert_eq!(extracted.outcome, ReextractOutcome::AlreadyExtracted);
        assert_eq!(extracted.write_lsn, 5);
        let inputs = owner
            .clone()
            .derivation_inputs(target, NonZeroUsize::new(10).unwrap())
            .await
            .unwrap();
        assert!(inputs.iter().all(|input| input.memory_id() != memory_id));
        assert_eq!(
            owner
                .clone()
                .reextract_for_caller(keyed(0x32), memory_id)
                .await
                .unwrap(),
            extracted
        );
        assert!(matches!(
            harness.drain.try_recv(),
            Err(flume::TryRecvError::Empty)
        ));
        assert!(matches!(
            owner
                .clone()
                .reextract_for_caller(keyed(0x33), fixture.memory(2))
                .await,
            Err(OpError::MemoryLifecycle(MemoryLifecycleReason::Forgotten))
        ));
        let sibling = fixture
            .first_party_caller(fixture.sibling)
            .with_operation_key([0x35; 16]);
        for (caller, id) in [
            (keyed(0x34), fixture.memory(11)),
            (sibling, memory_id),
            (
                keyed(0x36).delegated(Some(SubjectId::from_bytes([99; 16]))),
                memory_id,
            ),
        ] {
            assert!(matches!(
                owner.clone().reextract_for_caller(caller, id).await,
                Err(OpError::NotFound { what: "memory", .. })
            ));
        }
        let mut denied = caller.clone();
        denied.permissions &= !brain_metadata::api_keys::bits::ENCODE;
        assert!(matches!(
            owner.clone().reextract_for_caller(denied, memory_id).await,
            Err(OpError::Unauthorized(_))
        ));
        let mut unscoped = caller.clone();
        unscoped.space_id = SpaceId::NIL;
        assert!(matches!(
            owner
                .clone()
                .reextract_for_caller(unscoped, memory_id)
                .await,
            Err(OpError::SpaceRequired)
        ));
        assert!(matches!(
            owner.clone().reextract_for_caller(caller.clone().delegated(None), memory_id).await,
            Err(OpError::InvalidField { field, .. }) if field == "subject"
        ));
        assert!(matches!(
            harness.drain.try_recv(),
            Err(flume::TryRecvError::Empty)
        ));
        assert_eq!(owner.watermark.load(), 6);

        owner.clone().close().await;
        fixture.stored(fixture.first, |operation, _, _| {
            operation
                .with_scoped_snapshot(
                    |error| error.to_string(),
                    |txn, _| {
                        let history = HistorySnapshot::open(
                            txn,
                            HistoryRetention::new(10.try_into().unwrap(), NonZeroU64::MAX),
                            now_unix_nanos().unwrap(),
                        )
                        .unwrap();
                        let page = history
                            .page(memory_id, None, NonZeroUsize::new(10).unwrap())
                            .unwrap();
                        let retries: Vec<_> = page
                            .items
                            .iter()
                            .filter(|entry| entry.event.change == HistoryChange::Reextracted)
                            .collect();
                        let [retry] = retries.as_slice() else {
                            panic!("one committed retry must produce one history entry");
                        };
                        let (_, lsn, member) = retry.position.parts();
                        assert_eq!((lsn, member), (4, 0));
                        Ok(())
                    },
                )
                .unwrap();
        });
    });
}

/// An operator restore of an absent memory and a requeue of an empty space
/// both answer from the space's records without a WAL record.
#[test]
fn operator_writes_with_nothing_to_change_answer_without_wal() {
    use brain_storage::wal::payload::DerivationRequeueSelector;

    let fixture = Fixture::new();
    run_on_shard(move || async move {
        let (owner, drain) = fixture.owner();
        let space = fixture.first.space();
        assert_eq!(
            owner
                .clone()
                .restore_memory(NAMESPACE.into(), space, fixture.memory(1))
                .await
                .unwrap(),
            brain_ops::AdminRestoreOutcome::NotFound
        );
        assert_eq!(
            owner
                .clone()
                .requeue_derivations(NAMESPACE.into(), space, DerivationRequeueSelector::All)
                .await
                .unwrap(),
            SpaceRequeueOutcome::Requeued(SpaceRequeueReport::default())
        );
        assert!(matches!(drain.try_recv(), Err(flume::TryRecvError::Empty)));
        assert_eq!(owner.watermark.load(), 0);
        assert!(owner
            .clone()
            .link_targets(NonZeroUsize::MIN)
            .await
            .unwrap()
            .is_empty());
        owner.close().await;
    });
}

#[test]
fn operator_writes_mark_links_for_restore_and_requeue() {
    use brain_metadata::SpaceWork;
    use brain_ops::AdminRestoreOutcome;
    use brain_storage::wal::payload::DerivationRequeueSelector;

    async fn clear_links(fixture: &Fixture, owner: &Arc<SpaceOperations>) {
        let key = SlotKey::new(fixture.namespace, fixture.first.space()).unwrap();
        let observation = owner.hints.observe(key, SpaceWork::Links);
        assert!(owner.hints.clear(&owner.stores, observation).unwrap());
        let target = derivation::target(fixture, fixture.first);
        assert!(!owner
            .clone()
            .link_targets(NonZeroUsize::MIN)
            .await
            .unwrap()
            .contains(&target));
    }

    run_on_shard(|| async {
        let mut harness = TxnForgetHarness::new();
        let encode = harness.encode(1, 1);
        harness.commit_applied(1, vec![encode], vec![]).await;
        let mut forget = harness.forget(1, 2);
        forget.created_at_unix_nanos = now_unix_nanos().unwrap();
        harness.commit_applied(2, vec![], vec![forget]).await;

        let fixture = &harness.fixture;
        let owner = &harness.owner;
        clear_links(fixture, owner).await;
        let restore = glommio::spawn_local(owner.clone().restore_memory(
            NAMESPACE.into(),
            fixture.first.space(),
            fixture.memory(1),
        ));
        let message = harness.drain.recv_async().await.unwrap();
        assert_eq!(message.records[0].kind, WalRecordKind::SpaceTransaction);
        deliver(message, owner, Lsn(harness.next_lsn));
        assert_eq!(restore.await.unwrap(), AdminRestoreOutcome::Restored);
        assert_eq!(
            owner.clone().link_targets(NonZeroUsize::MIN).await.unwrap(),
            [derivation::target(fixture, fixture.first)],
            "restore must mark Links"
        );
        owner.clone().close().await;
    });

    run_on_shard(|| async {
        let fixture = Fixture::new();
        let (owner, drain) = fixture.owner();
        derivation::encode(&fixture, &owner, &drain, 1, 1).await;
        clear_links(&fixture, &owner).await;

        let requeue = owner.clone().requeue_derivations(
            NAMESPACE.into(),
            fixture.first.space(),
            DerivationRequeueSelector::All,
        );
        tokio::pin!(requeue);
        let result = tokio::select! {
            result = &mut requeue => result,
            message = drain.recv_async() => {
                deliver(message.unwrap(), &owner, Lsn(2));
                requeue.await
            }
        };
        assert!(matches!(
            result.unwrap(),
            SpaceRequeueOutcome::Requeued(report) if report.queued > 0
        ));
        assert_eq!(
            owner.clone().link_targets(NonZeroUsize::MIN).await.unwrap(),
            [derivation::target(&fixture, fixture.first)],
            "requeue must mark Links"
        );
        owner.close().await;
    });
}

#[test]
fn effective_memory_subject_refuses_registered_foreign_namespace_before_keys_or_wal() {
    let fixture = Fixture::new();
    run_on_shard(move || async move {
        let (owner, drain) = fixture.owner();
        let valid = fixture.first_party_caller(fixture.knowledge);
        let types = || {
            brain_ops::NativeSpaceRead::prepare(
                &valid,
                brain_protocol::envelope::request::RequestBody::EntityTypeList(
                    brain_protocol::EntityTypeListRequest {
                        limit: brain_protocol::ENTITY_TYPE_LIST_MAX_LIMIT,
                        cursor: Vec::new(),
                        act_as: None,
                    },
                ),
            )
            .unwrap()
        };
        let before = owner
            .clone()
            .read_space(valid.clone(), types())
            .await
            .unwrap();
        let request = RequestId::from([1; 16]);
        let intent = fixture.intent(fixture.knowledge, &valid, 1, request, 15);
        let foreign = RequestCaller::from_scope(
            fixture.knowledge.space(),
            [7; 16],
            [8; 16],
            FOREIGN_NAMESPACE.into(),
            brain_metadata::api_keys::bits::ENCODE,
        );
        assert!(matches!(
            owner.clone().persist_encode(foreign, intent).await,
            Err(OpError::Unauthorized(detail)) if detail.contains("authenticated namespace")
        ));
        assert!(matches!(drain.try_recv(), Err(flume::TryRecvError::Empty)));
        assert_eq!(
            owner
                .clone()
                .read_space(valid.clone(), types())
                .await
                .unwrap(),
            before
        );
        let foreign_path = fixture
            .stores
            .catalog()
            .lookup(fixture.foreign_namespace)
            .unwrap();
        assert!(!foreign_path.metadata_db().exists());
        owner.close().await;
        fixture.stored(fixture.knowledge, |operation, keys, binding| {
            assert!(keys.replay_payload_key(binding, None).is_err());
            assert!(operation.encode_receipt(request).unwrap().is_none());
        });
    });
}

#[test]
fn shared_resident_admission_commits_both_payload_keys_and_reopens_receipts() {
    let fixture = Fixture::new();
    run_on_shard(move || async move {
        let (owner, drain) = fixture.owner();
        let subject = SubjectId::from_bytes([9; 16]);
        for (slot, subject) in [(1, None), (2, Some(subject))] {
            let caller = fixture.caller(fixture.first, subject);
            let request = RequestId::from([slot as u8; 16]);
            let intent = fixture.intent(fixture.first, &caller, slot, request, 11);
            let write = glommio::spawn_local(owner.clone().persist_encode(caller, intent));
            let message = drain.recv_async().await.unwrap();
            expect_payload(&message, fixture.first);
            let lsn = Lsn(slot);
            deliver(message, &owner, lsn);
            let receipt = write.await.unwrap();
            assert_eq!(receipt.lsn(), lsn);
            assert_eq!(receipt.request_id(), request);
            assert_eq!(receipt.memory_id(), fixture.memory(slot));
            assert_eq!(receipt.ingested_at(), 100);
            assert_eq!(owner.watermark.load(), lsn.raw());
        }
        owner.close().await;

        // The committed generation holds both payload keys and both rows.
        fixture.stored(fixture.first, |operation, source, binding| {
            for (slot, subject) in [(1, None), (2, Some(subject))] {
                let keys = source.replay_payload_key(binding, subject).unwrap();
                let (row, text, vector) = operation
                    .memory_content_get(fixture.memory(slot), &keys)
                    .unwrap()
                    .unwrap();
                assert_eq!(row.encoded_at_lsn, slot);
                assert_eq!(row.subject(), subject);
                assert_eq!(text.as_deref(), Some(TEXT));
                assert_eq!(vector, Some(VECTOR));
            }
        });

        // A fresh owner serves the same rows and receipts using existing-only custody.
        let (reopened, drain) = fixture.owner();
        for (slot, subject) in [(1, None), (2, Some(subject))] {
            let caller = fixture.caller(fixture.first, subject);
            let request = RequestId::from([slot as u8; 16]);
            let inspected = reopened
                .clone()
                .inspect(
                    caller.clone(),
                    MemoryInspectRequest {
                        limit: None,
                        cursors: Default::default(),
                        trace: false,
                        memory_id: fixture.memory(slot).raw(),
                        section_limit: None,
                        as_of: None,
                        include: vec![brain_protocol::ops::memory::MemoryInspectInclude::Vector],
                        act_as: None,
                    },
                )
                .await
                .unwrap();
            assert_eq!(inspected.text, TEXT);
            assert_eq!(inspected.artifact.vector, VECTOR.to_vec());
            let repeat = fixture.intent(fixture.first, &caller, slot, request, 11);
            let receipt = reopened
                .clone()
                .persist_encode(caller.clone(), repeat)
                .await
                .unwrap();
            assert_eq!(receipt.lsn(), Lsn(slot));
            let conflict = fixture.intent(fixture.first, &caller, slot, request, 12);
            assert!(matches!(
                reopened.clone().persist_encode(caller, conflict).await,
                Err(OpError::Conflict(_)),
            ));
            assert!(matches!(drain.try_recv(), Err(flume::TryRecvError::Empty)));
        }
        reopened.close().await;
    });
}

#[test]
fn shared_resident_admission_refuses_wrong_scope_and_actor_before_wal() {
    let fixture = Fixture::new();
    run_on_shard(move || async move {
        let (owner, drain) = fixture.owner();
        let caller = fixture.caller(fixture.first, None);
        let subject = fixture.caller(fixture.first, Some(SubjectId::from_bytes([9; 16])));
        let wrong_tier = RequestCaller::from_scope(
            fixture.first.space(),
            [7; 16],
            [0; 16],
            NAMESPACE.into(),
            brain_metadata::api_keys::bits::ENCODE,
        );
        let older = SpaceIdentity::new(
            fixture.first.namespace(),
            fixture.first.space(),
            uuid::Uuid::from_bytes([51; 16]),
        )
        .unwrap();
        let request = RequestId::from([1; 16]);
        for (identity, source, authority) in [
            (older, &caller, &caller),
            (fixture.first, &caller, &subject),
            (fixture.first, &caller, &wrong_tier),
        ] {
            assert!(matches!(
                owner
                    .clone()
                    .persist_encode(
                        authority.clone(),
                        fixture.intent(identity, source, 1, request, 11),
                    )
                    .await,
                Err(OpError::Unauthorized(_))
            ));
            assert!(matches!(drain.try_recv(), Err(flume::TryRecvError::Empty)));
        }
        owner.close().await;
        fixture.stored(fixture.first, |operation, keys, binding| {
            assert!(operation.encode_receipt(request).unwrap().is_none());
            assert!(keys.replay_payload_key(binding, None).is_err());
            assert!(keys
                .replay_payload_key(binding, subject.mention_subject())
                .is_err());
        });
    });
}

#[test]
fn shared_resident_admission_survives_observer_drop() {
    let fixture = Fixture::new();
    run_on_shard(move || async move {
        let (owner, drain) = fixture.owner();
        let caller = fixture.caller(fixture.first, None);
        let request = RequestId::from([1; 16]);
        let intent = fixture.intent(fixture.first, &caller, 1, request, 11);
        let (permit_tx, permit_rx) = dispatch_permit_channel(1);
        let (reply, observer) = flume::bounded(1);
        let worker = owner.clone();
        admit_and_spawn(permit_rx.clone(), permit_tx, move || async move {
            let result = worker.persist_encode(caller, intent).await;
            let _ = reply.send(result);
        })
        .await;

        let message = drain.recv_async().await.unwrap();
        expect_payload(&message, fixture.first);
        drop(observer);
        assert!(matches!(
            permit_rx.try_recv(),
            Err(flume::TryRecvError::Empty)
        ));
        assert_eq!(owner.watermark.load(), 0);

        deliver(message, &owner, Lsn(1));
        permit_rx.recv_async().await.unwrap();
        assert_eq!(owner.watermark.load(), 1);
        let caller = fixture.caller(fixture.first, None);
        let repeat = fixture.intent(fixture.first, &caller, 1, request, 11);
        let receipt = owner.clone().persist_encode(caller, repeat).await.unwrap();
        assert_eq!(receipt.memory_id(), fixture.memory(1));
        assert_eq!(receipt.lsn(), Lsn(1));
        assert!(matches!(drain.try_recv(), Err(flume::TryRecvError::Empty)));
        owner.close().await;
        fixture.stored(fixture.first, |operation, _, _| {
            let receipt = operation.encode_receipt(request).unwrap().unwrap();
            assert_eq!(receipt.lsn(), Lsn(1));
        });
    });
}

#[test]
fn shared_resident_admission_commit_failure_retains_checkpoint_gap_and_owner() {
    let fixture = Fixture::new();
    run_on_shard(move || async move {
        let (owner, drain) = fixture.owner();
        let caller = fixture.caller(fixture.first, None);
        let request = RequestId::from([1; 16]);
        let intent = fixture.intent(fixture.first, &caller, 1, request, 11);
        let write = glommio::spawn_local(owner.clone().persist_encode(caller, intent));
        let message = drain.recv_async().await.unwrap();
        expect_payload(&message, fixture.first);
        let paths = fixture.frame_paths(fixture.first);
        let vectors = paths.vectors();
        let moved = paths.root().join("detached-vectors");
        brain_blocking::spawn(move || {
            std::fs::rename(&vectors, moved).unwrap();
            std::fs::create_dir(vectors).unwrap();
        })
        .await;
        deliver(message, &owner, Lsn(1));
        assert!(matches!(write.await, Err(OpError::PermanentFault(_))));

        // The drain has reserved the unresolved exact LSN. A later successful
        // range can complete without advancing a checkpoint through it.
        owner.watermark.reserve(2, 2);
        owner.watermark.commit(2, 2);
        assert_eq!(owner.watermark.load(), 0);
        assert_space_faulted(&fixture, &owner, request).await;
        assert!(matches!(drain.try_recv(), Err(flume::TryRecvError::Empty)));
        owner.clone().close().await;
        assert_eq!(owner.watermark.load(), 0);
    });
}

#[test]
fn shared_resident_admission_ambiguous_append_faults_without_claiming_a_commit() {
    let fixture = Fixture::new();
    run_on_shard(move || async move {
        let (owner, drain) = fixture.owner();
        let caller = fixture.caller(fixture.first, None);
        let request = RequestId::from([1; 16]);
        let intent = fixture.intent(fixture.first, &caller, 1, request, 11);
        let write = glommio::spawn_local(owner.clone().persist_encode(caller, intent));
        let message = drain.recv_async().await.unwrap();
        expect_payload(&message, fixture.first);
        // Losing the reply yields no trustworthy LSN at the submitting owner.
        drop(message.reply);
        assert!(matches!(write.await, Err(OpError::PermanentFault(_))));
        assert_space_faulted(&fixture, &owner, request).await;
        assert!(matches!(drain.try_recv(), Err(flume::TryRecvError::Empty)));
        assert_eq!(owner.watermark.load(), 0);
        owner.close().await;
    });
}

/// A write admitted to its space's lane runs to its disposition even when
/// its caller stops waiting: the synced record applies, and the watermark
/// advances through it.
#[test]
fn shared_resident_admission_canceled_caller_still_applies_its_synced_write() {
    let fixture = Fixture::new();
    run_on_shard(move || async move {
        let (owner, drain) = fixture.owner();
        let caller = fixture.caller(fixture.first, None);
        let request = RequestId::from([1; 16]);
        let intent = fixture.intent(fixture.first, &caller, 1, request, 11);
        let task = glommio::spawn_local(owner.clone().persist_encode(caller, intent));
        let message = drain.recv_async().await.unwrap();
        expect_payload(&message, fixture.first);
        assert!(task.cancel().await.is_none());
        deliver(message, &owner, Lsn(1));

        // Closing waits for the lane to finish the write.
        owner.clone().close().await;
        assert_eq!(owner.watermark.load(), 1);
        assert!(matches!(drain.try_recv(), Err(flume::TryRecvError::Empty)));
        fixture.stored(fixture.first, |operation, keys, binding| {
            let receipt = operation.encode_receipt(request).unwrap().unwrap();
            assert_eq!(receipt.lsn(), Lsn(1));
            let payload_key = keys.replay_payload_key(binding, None).unwrap();
            assert!(operation
                .memory_content_get(fixture.memory(1), &payload_key)
                .unwrap()
                .is_some());
        });
    });
}

/// A faulted space answers PermanentFault to a read and to a write, and the
/// write issues no WAL record.
async fn assert_space_faulted(fixture: &Fixture, owner: &Arc<SpaceOperations>, request: RequestId) {
    let caller = fixture.caller(fixture.first, None);
    let retry = fixture.intent(fixture.first, &caller, 1, request, 11);
    assert!(matches!(
        owner.clone().persist_encode(caller.clone(), retry).await,
        Err(OpError::PermanentFault(_))
    ));
    assert!(matches!(
        owner
            .clone()
            .inspect(
                caller,
                MemoryInspectRequest {
                    limit: None,
                    cursors: Default::default(),
                    trace: false,
                    memory_id: fixture.memory(1).raw(),
                    section_limit: None,
                    as_of: None,
                    include: Vec::new(),
                    act_as: None,
                },
            )
            .await,
        Err(OpError::PermanentFault(_))
    ));
}

mod attachment_derivation;
mod consolidation;
mod consolidation_hint;
mod consolidation_reads;
mod derivation_corrections;
mod derivation_events;
mod derivation_member_refusals;
mod derived_reads;
mod disk_ivf_build;
mod disk_ivf_recall;
mod entity_filtered_recall;
mod fact_memory_documents;
mod isolation;
mod key_rotation;
mod lexical_publisher;
mod maintenance_on_unavailable_storage;
mod memory_ann_build;
mod memory_lexical_write_cost;
mod retire;
mod session_delete;
mod statement_vectors;
mod subject_erase;
mod term_summary_build;
mod write_lane_precedence;

mod derivation {
    use super::*;
    use brain_protocol::envelope::request::RequestBody;
    use brain_workers::workers::{
        DerivationMemberOutcome, SpaceDerivationInput, SpaceDerivationPort,
        SpaceDerivationPortError,
    };

    use super::super::adapters::SpaceDerivationAdapter;

    const SUBJECT: [u8; 16] = [9; 16];

    fn subject_caller(fixture: &Fixture, identity: SpaceIdentity) -> RequestCaller {
        fixture.caller(identity, Some(SubjectId::from_bytes(SUBJECT)))
    }

    pub fn target(fixture: &Fixture, identity: SpaceIdentity) -> SpaceDerivationTarget {
        SpaceDerivationTarget::new(fixture.namespace, identity.space())
    }

    pub async fn encode(
        fixture: &Fixture,
        owner: &Arc<SpaceOperations>,
        drain: &flume::Receiver<WalAppendMessage>,
        slot: u64,
        lsn: u64,
    ) {
        let caller = subject_caller(fixture, fixture.first);
        let request = RequestId::from([slot as u8; 16]);
        let intent = fixture.intent(fixture.first, &caller, slot, request, 11);
        let write = glommio::spawn_local(owner.clone().persist_encode(caller, intent));
        let message = drain.recv_async().await.unwrap();
        deliver(message, owner, Lsn(lsn));
        write.await.unwrap();
    }

    /// Commits `members` until the owner holds none back, delivering each
    /// record at the next LSN from `lsn`. Answers each member's last outcome
    /// in input order, the origins of every record issued, and the next LSN.
    pub async fn commit_until_settled(
        owner: &Arc<SpaceOperations>,
        drain: &flume::Receiver<WalAppendMessage>,
        first: SpaceDerivationTarget,
        members: Vec<brain_workers::workers::SpaceDerivationMember>,
        mut lsn: u64,
    ) -> (
        Vec<DerivationMemberOutcome>,
        Vec<Vec<brain_storage::wal::payload::SpaceDerivationOrigin>>,
        u64,
    ) {
        let mut answers: Vec<Option<DerivationMemberOutcome>> =
            members.iter().map(|_| None).collect();
        let mut pending: Vec<_> = members.into_iter().enumerate().collect();
        let mut records = Vec::new();
        while !pending.is_empty() {
            let (indices, batch): (Vec<_>, Vec<_>) = pending.into_iter().unzip();
            let commit = glommio::spawn_local(owner.clone().commit_derivations(
                first,
                batch,
                brain_workers::workers::CommitGate::default(),
            ));
            let message = drain.recv_async().await.unwrap();
            let [record] = message.records.as_slice() else {
                panic!("a derivation batch issues one WAL record");
            };
            let payload =
                brain_storage::wal::payload::SpaceDerivationPayload::decode(&record.payload)
                    .unwrap();
            records.push(payload.entries().iter().map(|e| e.origin()).collect());
            deliver(message, owner, Lsn(lsn));
            lsn += 1;
            pending = Vec::new();
            for (index, outcome) in indices.into_iter().zip(commit.await.unwrap()) {
                match outcome {
                    DerivationMemberOutcome::HeldBack { member, .. } => {
                        pending.push((index, *member));
                    }
                    other => answers[index] = Some(other),
                }
            }
        }
        let answers = answers
            .into_iter()
            .map(|answer| answer.expect("every member is answered"))
            .collect();
        (answers, records, lsn)
    }

    /// Commits `slot`'s unrelated fact alone at `lsn`, so the entities every
    /// fixture memory shares, its subject and speaker, exist before a batch
    /// whose members would otherwise each create them.
    pub async fn commit_alone(
        fixture: &Fixture,
        owner: &Arc<SpaceOperations>,
        drain: &flume::Receiver<WalAppendMessage>,
        slot: u64,
        lsn: u64,
    ) {
        let first = target(fixture, fixture.first);
        let member = AssertionFixture::unrelated(slot)
            .load(owner, first, fixture.memory(slot))
            .await;
        let commit = glommio::spawn_local(owner.clone().commit_derivations(
            first,
            vec![member],
            brain_workers::workers::CommitGate::default(),
        ));
        deliver(drain.recv_async().await.unwrap(), owner, Lsn(lsn));
        let outcomes = commit.await.unwrap();
        assert!(
            matches!(outcomes.as_slice(), [DerivationMemberOutcome::Committed(_)]),
            "{outcomes:?}"
        );
    }

    async fn read(
        owner: &Arc<SpaceOperations>,
        caller: &RequestCaller,
        body: RequestBody,
    ) -> ResponseBody {
        let read = brain_ops::NativeSpaceRead::prepare(caller, body).unwrap();
        owner
            .clone()
            .read_space(caller.clone(), read)
            .await
            .unwrap()
    }

    /// What [`statement_vectors_awaiting_visibility`] left in the space.
    pub struct AwaitingVisibility {
        /// The statement whose stored vector awaits visibility to recall.
        pub stored: StatementId,
        /// A claimed statement-vector job of the second derivation, not yet
        /// stored.
        pub claimed: brain_workers::workers::space_statement_vectors::StatementEmbedJob,
        /// The next LSN the caller delivers.
        pub next_lsn: u64,
    }

    /// The model fingerprint the seeded statement vectors are stored under.
    pub const SEEDED_MODEL: [u8; 16] = [0x5E; 16];

    /// Seeds the space with a stored statement vector that awaits visibility
    /// to recall through the real write path: ENCODE admits memories 1 and 2,
    /// an extractor derivation of each commits its statements (each joins
    /// its memory's write as a StatementVectors obligation), the
    /// statement-vector worker claims both, and stores the first while the
    /// generation's resident statement set is cold. The ENCODE of memory 1
    /// waits on that vector's visibility. Delivers LSNs from `lsn`. Needs a
    /// [`Fixture::with_statement_vector_assertions`] fixture and an owner
    /// serving statement vectors with a batch of at least two.
    pub async fn statement_vectors_awaiting_visibility(
        fixture: &Fixture,
        owner: &Arc<SpaceOperations>,
        drain: &flume::Receiver<WalAppendMessage>,
        lsn: u64,
    ) -> AwaitingVisibility {
        let space = target(fixture, fixture.first);
        encode(fixture, owner, drain, 1, lsn).await;
        encode(fixture, owner, drain, 2, lsn + 1).await;
        let mut lsn = lsn + 2;
        for (fixture_assertion, memory) in [
            (AssertionFixture::PERSON, fixture.memory(1)),
            (AssertionFixture::ORGANIZATION, fixture.memory(2)),
        ] {
            let member = fixture_assertion.load(owner, space, memory).await;
            let commit = glommio::spawn_local(owner.clone().commit_derivations(
                space,
                vec![member],
                brain_workers::workers::CommitGate::default(),
            ));
            deliver(drain.recv_async().await.unwrap(), owner, Lsn(lsn));
            lsn += 1;
            let outcomes = commit.await.unwrap();
            assert!(
                matches!(outcomes.as_slice(), [DerivationMemberOutcome::Committed(_)]),
                "{outcomes:?}"
            );
        }
        let load = owner
            .clone()
            .statement_embed_load(space, NonZeroUsize::new(2).unwrap())
            .await
            .unwrap();
        let [first, second] = load.jobs() else {
            panic!("both derivations queue a statement vector: {load:?}");
        };
        let stored = first.id();
        let claimed = brain_workers::workers::space_statement_vectors::StatementEmbedJob::new(
            second.id(),
            second.token(),
            second.text().to_owned(),
            second.sealed_under(),
        );
        let store = glommio::spawn_local(owner.clone().store_statement_vectors(
            space,
            SEEDED_MODEL,
            vec![
                brain_workers::workers::space_statement_vectors::EmbeddedStatement::new(
                    first.id(),
                    first.token(),
                    first.sealed_under(),
                    Box::new(VECTOR),
                ),
            ],
            Vec::new(),
        ));
        deliver(drain.recv_async().await.unwrap(), owner, Lsn(lsn));
        assert_eq!(store.await.unwrap(), 1);
        assert_eq!(awaiting_visibility(fixture, owner).await, vec![stored]);
        AwaitingVisibility {
            stored,
            claimed,
            next_lsn: lsn + 1,
        }
    }

    /// The statements whose stored vectors still await visibility to recall.
    pub async fn awaiting_visibility(
        fixture: &Fixture,
        owner: &Arc<SpaceOperations>,
    ) -> Vec<StatementId> {
        let key = SlotKey::new(fixture.namespace, fixture.first.space()).unwrap();
        let read = owner
            .published(key, JobClass::Foreground, None)
            .await
            .unwrap()
            .read()
            .unwrap();
        read.records()
            .with_scoped_snapshot(unavailable, |txn, _| {
                brain_metadata::StatementEmbedCandidate::awaiting_visibility(txn)
                    .map_err(unavailable)
            })
            .unwrap()
            .into_iter()
            .map(|(id, _)| id)
            .collect()
    }

    /// The writes of the space still waiting on a statement-vector stage.
    pub async fn statement_vector_stage_pending(
        fixture: &Fixture,
        owner: &Arc<SpaceOperations>,
    ) -> u64 {
        let key = SlotKey::new(fixture.namespace, fixture.first.space()).unwrap();
        let read = owner
            .published(key, JobClass::Foreground, None)
            .await
            .unwrap()
            .read()
            .unwrap();
        read.records()
            .with_scoped_snapshot(unavailable, |txn, _| {
                brain_metadata::read_status(txn).map_err(unavailable)
            })
            .unwrap()
            .counts(brain_metadata::ReportedStage::StatementVectors)
            .pending()
    }

    pub async fn organization_type(owner: &Arc<SpaceOperations>, caller: &RequestCaller) -> u32 {
        let ResponseBody::EntityTypeList(types) = read(
            owner,
            caller,
            RequestBody::EntityTypeList(brain_protocol::EntityTypeListRequest {
                limit: brain_protocol::ENTITY_TYPE_LIST_MAX_LIMIT,
                cursor: Vec::new(),
                act_as: None,
            }),
        )
        .await
        else {
            panic!("ENTITY_TYPE_LIST answers a type list");
        };
        types
            .items
            .iter()
            .find(|item| item.type_qname.ends_with(":Concept"))
            .unwrap_or_else(|| panic!("the generation resolves Organization: {:?}", types.items))
            .entity_type_id
    }

    async fn entity_names(
        owner: &Arc<SpaceOperations>,
        caller: &RequestCaller,
        entity_type_id: u32,
    ) -> Vec<(EntityId, Option<String>)> {
        let ResponseBody::EntityList(list) = read(
            owner,
            caller,
            RequestBody::EntityList(brain_protocol::EntityListRequest {
                entity_type_id,
                name_prefix: String::new(),
                kind: String::new(),
                mention_count_min: 0,
                include_tombstoned: false,
                include_merged: false,
                limit: 100,
                cursor: Vec::new(),
                act_as: None,
            }),
        )
        .await
        else {
            panic!("ENTITY_LIST answers an entity list");
        };
        list.items
            .into_iter()
            .map(|item| {
                (
                    EntityId::from(item.entity.entity_id),
                    item.entity.canonical_name,
                )
            })
            .collect()
    }

    #[test]
    fn derivation_commit_fills_the_space_graph_and_leaves_the_sibling_empty() {
        let fixture = Fixture::with_assertion_schema();
        run_on_shard(move || async move {
            let (owner, drain) = fixture.owner();
            encode(&fixture, &owner, &drain, 1, 2).await;
            let first = target(&fixture, fixture.first);
            let limit = NonZeroUsize::new(4).unwrap();
            assert_eq!(
                owner
                    .clone()
                    .derivation_targets(limit, &mut None)
                    .await
                    .unwrap(),
                [first]
            );

            let inputs = owner.clone().derivation_inputs(first, limit).await.unwrap();
            let [input] = inputs.as_slice() else {
                panic!("one queued memory, got {}", inputs.len());
            };
            assert_eq!(input.memory_id(), fixture.memory(1));
            let active = input.active().expect("queued memory is live");
            assert_eq!(&**active.text(), TEXT);
            assert_eq!(active.subject(), Some(SubjectId::from_bytes(SUBJECT)));
            assert_eq!(active.namespace_name(), NAMESPACE);

            let commit = glommio::spawn_local(owner.clone().commit_derivations(
                first,
                vec![AssertionFixture::ORGANIZATION.member(input)],
                brain_workers::workers::CommitGate::default(),
            ));
            let message = drain.recv_async().await.unwrap();
            let [record] = message.records.as_slice() else {
                panic!("a derivation issues one WAL record");
            };
            assert_eq!(record.kind, WalRecordKind::SpaceDerivation);
            deliver(message, &owner, Lsn(3));
            let outcomes = commit.await.unwrap();
            let [DerivationMemberOutcome::Committed(committed)] = outcomes.as_slice() else {
                panic!("one member commits: {outcomes:?}");
            };
            let committed = committed.clone();
            assert_eq!(committed.counts().entities, 1);
            assert_eq!(committed.counts().statements, 1);
            let documents = committed.into_documents();
            assert_eq!(documents.len(), 1);
            assert_eq!(documents[0].subject_name, "Acme Corporation");
            assert_eq!(owner.watermark.load(), 3);

            let caller = subject_caller(&fixture, fixture.first);
            let concept = organization_type(&owner, &caller).await;
            let names = entity_names(&owner, &caller, concept).await;
            assert_eq!(names.len(), 1, "{names:?}");
            assert_eq!(names[0].1.as_deref(), Some("Acme Corporation"));
            let sibling = subject_caller(&fixture, fixture.sibling);
            assert!(entity_names(&owner, &sibling, concept).await.is_empty());

            // The drained space reports no input and loses its hint.
            assert!(owner
                .clone()
                .derivation_inputs(first, limit)
                .await
                .unwrap()
                .is_empty());
            assert!(owner
                .clone()
                .derivation_targets(limit, &mut None)
                .await
                .unwrap()
                .is_empty());
            assert!(matches!(drain.try_recv(), Err(flume::TryRecvError::Empty)));
            owner.close().await;
        });
    }

    #[test]
    fn derivation_tracked_inputs_keep_nonempty_hint() {
        let fixture = Fixture::new();
        run_on_shard(move || async move {
            let (owner, drain) = fixture.owner();
            encode(&fixture, &owner, &drain, 1, 1).await;
            let first = target(&fixture, fixture.first);
            let limit = NonZeroUsize::new(4).unwrap();

            assert!(owner
                .clone()
                .derivation_tracked_inputs(first, vec![fixture.memory(2)])
                .await
                .unwrap()
                .is_empty());
            assert_eq!(
                owner
                    .clone()
                    .derivation_targets(limit, &mut None)
                    .await
                    .unwrap(),
                [first]
            );

            let inputs = owner
                .clone()
                .derivation_tracked_inputs(first, vec![fixture.memory(2), fixture.memory(1)])
                .await
                .unwrap();
            let [input] = inputs.as_slice() else {
                panic!("one queued memory, got {}", inputs.len());
            };
            assert_eq!(input.memory_id(), fixture.memory(1));
            let input = input.active().expect("queued memory is live");
            assert_eq!(&**input.text(), TEXT);
            assert_eq!(input.subject(), Some(SubjectId::from_bytes(SUBJECT)));

            let adapter = SpaceDerivationAdapter::new(owner.clone());
            let oversized = adapter
                .load_tracked(
                    first,
                    vec![fixture.memory(1); SpaceDerivationInput::MAX_TRACKED_IDS + 1],
                )
                .await;
            assert!(matches!(
                oversized,
                Err(SpaceDerivationPortError::Refused(_))
            ));
            owner.close().await;
        });
    }

    #[test]
    fn a_batch_records_each_fresh_member_once_in_write_order() {
        let fixture = Fixture::with_assertion_schema();
        run_on_shard(move || async move {
            let (owner, drain) = fixture.owner();
            for slot in 1..=5 {
                encode(&fixture, &owner, &drain, slot, slot + 1).await;
            }
            commit_alone(&fixture, &owner, &drain, 5, 7).await;
            let first = target(&fixture, fixture.first);
            let adapter = SpaceDerivationAdapter::new(owner.clone());
            let mut settlements = Vec::new();
            for slot in 1..=4 {
                let memory = fixture.memory(slot);
                let mut inputs = owner
                    .clone()
                    .derivation_tracked_inputs(first, vec![memory])
                    .await
                    .unwrap();
                let input = inputs.pop().unwrap();
                let input = if slot == 3 {
                    let active = input.active().unwrap();
                    let attempt = active.attempt();
                    let stale =
                        brain_core::nodes::assertion_derivation::DerivationAttemptContext::new(
                            attempt.key(),
                            1,
                            attempt.source_context().cloned(),
                            attempt.ingested_at(),
                            Arc::new(attempt.schema().clone()),
                        )
                        .unwrap();
                    SpaceDerivationInput::new(
                        stale,
                        Arc::clone(active.text()),
                        NAMESPACE.into(),
                        active.session_id(),
                        active.kind(),
                        active.subject(),
                    )
                } else {
                    input
                };
                settlements.push(AssertionFixture::unrelated(slot).member(&input));
            }
            drop(adapter);
            let (outcomes, records, next) =
                commit_until_settled(&owner, &drain, first, settlements, 8).await;
            let recorded: Vec<_> = records.concat();
            assert_eq!(
                recorded,
                [1, 2, 4].map(|slot| {
                    brain_storage::wal::payload::SpaceDerivationOrigin::Extraction {
                        memory_id: fixture.memory(slot),
                    }
                }),
                "each fresh member is recorded once, in write order; the stale one never"
            );
            assert!(matches!(drain.try_recv(), Err(flume::TryRecvError::Empty)));
            assert_eq!(outcomes.len(), 4, "{outcomes:?}");
            for (index, outcome) in outcomes.iter().enumerate() {
                match (index, outcome) {
                    (2, DerivationMemberOutcome::Stale) => {}
                    (2, other) => panic!("the stale member must reload: {other:?}"),
                    (_, DerivationMemberOutcome::Committed(committed)) => {
                        assert_eq!(committed.counts().statements, 1);
                    }
                    (_, other) => panic!("member {index} commits: {other:?}"),
                }
            }
            assert_eq!(owner.watermark.load(), next - 1);

            let limit = NonZeroUsize::new(8).unwrap();
            let queued: Vec<_> = owner
                .clone()
                .derivation_inputs(first, limit)
                .await
                .unwrap()
                .iter()
                .map(|input| input.memory_id())
                .collect();
            assert_eq!(
                queued,
                [fixture.memory(3)],
                "only the stale member stays queued"
            );
            owner.close().await;
        });
    }

    #[test]
    fn a_member_naming_an_entity_an_earlier_member_creates_commits_after_it_and_binds_to_it() {
        let fixture = Fixture::with_assertion_schema();
        run_on_shard(move || async move {
            let (owner, drain) = fixture.owner();
            for slot in 1..=2 {
                encode(&fixture, &owner, &drain, slot, slot + 1).await;
            }
            let first = target(&fixture, fixture.first);
            let first_member = AssertionFixture::ORGANIZATION
                .load(&owner, first, fixture.memory(1))
                .await;
            let second_member = AssertionFixture {
                object: "Shelbyville",
                ..AssertionFixture::ORGANIZATION
            }
            .load(&owner, first, fixture.memory(2))
            .await;
            let commit = glommio::spawn_local(owner.clone().commit_derivations(
                first,
                vec![first_member, second_member],
                brain_workers::workers::CommitGate::default(),
            ));
            let message = drain.recv_async().await.unwrap();
            let [record] = message.records.as_slice() else {
                panic!("a derivation batch issues one WAL record");
            };
            let payload =
                brain_storage::wal::payload::SpaceDerivationPayload::decode(&record.payload)
                    .unwrap();
            assert_eq!(
                payload.entries().len(),
                1,
                "the member that names the entity the first creates waits for it"
            );
            deliver(message, &owner, Lsn(4));
            let mut outcomes = commit.await.unwrap().into_iter();
            let Some(DerivationMemberOutcome::Committed(creator)) = outcomes.next() else {
                panic!("the first member commits");
            };
            let Some(DerivationMemberOutcome::HeldBack {
                cause: brain_core::commit_counts::HeldBack::Conflict,
                member,
                ..
            }) = outcomes.next()
            else {
                panic!("the second member waits for the first");
            };
            assert_eq!(creator.counts().entities, 1);

            let commit = glommio::spawn_local(owner.clone().commit_derivations(
                first,
                vec![*member],
                brain_workers::workers::CommitGate::default(),
            ));
            let message = drain.recv_async().await.unwrap();
            deliver(message, &owner, Lsn(5));
            let outcomes = commit.await.unwrap();
            let [DerivationMemberOutcome::Committed(fact)] = outcomes.as_slice() else {
                panic!("the waiting member commits: {outcomes:?}");
            };
            assert_eq!(fact.counts().statements, 1);
            assert_eq!(owner.watermark.load(), 5);
            assert!(owner
                .clone()
                .derivation_inputs(first, NonZeroUsize::new(4).unwrap())
                .await
                .unwrap()
                .is_empty());
            owner.close().await;
        });
    }

    /// A clear decided after the queue refilled keeps the hint: the lane
    /// re-reads the queue under the space's writer. A clear of a space whose
    /// queue is empty removes it.
    #[test]
    fn hint_clear_keeps_the_hint_when_the_queue_refilled() {
        let fixture = Fixture::new();
        run_on_shard(move || async move {
            let (owner, drain) = fixture.owner();
            let limit = NonZeroUsize::new(4).unwrap();
            let first = SlotKey::new(fixture.namespace, fixture.first.space()).unwrap();
            let sibling = SlotKey::new(fixture.namespace, fixture.sibling.space()).unwrap();

            // The extractor saw the queue empty; an ENCODE refilled it before
            // the clear reached the lane.
            encode(&fixture, &owner, &drain, 1, 1).await;
            let cleared = owner
                .submit(
                    first,
                    super::super::derivation::HintClear::of(brain_metadata::SpaceWork::Derivation),
                    JobClass::Background,
                    None,
                )
                .await
                .unwrap();
            assert!(!cleared, "a refilled queue keeps its hint");
            assert_eq!(
                owner
                    .clone()
                    .derivation_targets(limit, &mut None)
                    .await
                    .unwrap(),
                [target(&fixture, fixture.first)]
            );
            assert_eq!(owner.derivation_backlog().depth(), 1);

            // A marked space whose queue is empty loses its hint.
            let stores = owner.stores.clone();
            let marking = Arc::clone(&owner);
            brain_blocking::spawn(move || {
                marking
                    .hints
                    .mark(&stores, sibling, brain_metadata::SpaceWork::Derivation, 1)
            })
            .await
            .unwrap();
            let cleared = owner
                .submit(
                    sibling,
                    super::super::derivation::HintClear::of(brain_metadata::SpaceWork::Derivation),
                    JobClass::Background,
                    None,
                )
                .await
                .unwrap();
            assert!(cleared, "an empty queue clears its hint");
            assert_eq!(
                owner
                    .clone()
                    .derivation_targets(limit, &mut None)
                    .await
                    .unwrap(),
                [target(&fixture, fixture.first)]
            );
            owner.close().await;
        });
    }

    #[test]
    fn derivation_fast_path_drains_a_hinted_space_every_cycle() {
        let fixture = Fixture::new();
        run_on_shard(move || async move {
            let (owner, drain) = fixture.owner();
            for slot in 1..=3 {
                encode(&fixture, &owner, &drain, slot, slot).await;
            }

            let first = target(&fixture, fixture.first);
            let limit = NonZeroUsize::MIN;
            let mut cursor = None;
            let mut drained = 0;
            let mut listings = Vec::new();
            for cycle in 1..=3 {
                let page = owner
                    .clone()
                    .derivation_targets(limit, &mut cursor)
                    .await
                    .unwrap();
                if page == [first] {
                    let inputs = owner.clone().derivation_inputs(first, limit).await.unwrap();
                    let [input] = inputs.as_slice() else {
                        panic!("cycle {cycle} must load one memory");
                    };
                    let settle = glommio::spawn_local(owner.clone().commit_derivations(
                        first,
                        vec![brain_workers::workers::SpaceDerivationMember::failed(
                            input.active().unwrap(),
                            brain_core::nodes::assertion_derivation::DerivationReceipt::new(
                                brain_core::nodes::assertion_derivation::StageState::Failed(
                                    brain_core::nodes::assertion_derivation::DetectFailure::Unavailable,
                                ),
                                brain_core::nodes::assertion_derivation::StageState::NotRun,
                                brain_core::nodes::assertion_derivation::StageState::NotRun,
                            ).unwrap(),
                        ).unwrap()], brain_workers::workers::CommitGate::default(),
                    ));
                    deliver(drain.recv_async().await.unwrap(), &owner, Lsn(3 + cycle));
                    assert!(matches!(
                        settle.await.unwrap().as_slice(),
                        [DerivationMemberOutcome::Committed(_)]
                    ));
                    drained += 1;
                }
                listings.push(page.len());
            }
            assert_eq!(listings, [1, 1, 1], "target counts across three cycles");
            assert_eq!(drained, 3, "one drain per cycle");
            owner.close().await;
        });
    }

    #[test]
    fn derivation_fresh_space_reached_within_two_cycles_amid_many_hints() {
        use brain_metadata::{work_pending_mark, SpaceWork};

        for stored_hints in [2_u8, 200] {
            let fixture = Fixture::new();
            run_on_shard(move || async move {
                let (owner, drain) = fixture.owner();
                let namespace = fixture.namespace;
                let stores = fixture.stores.clone();
                let stored_space = |index| {
                    let mut bytes = [1; 16];
                    bytes[15] = index;
                    SpaceId::from(bytes)
                };
                let cold_key = SlotKey::new(namespace, stored_space(0)).unwrap();
                let limit = NonZeroUsize::MIN;
                assert!(owner
                    .clone()
                    .derivation_targets(limit, &mut None)
                    .await
                    .unwrap()
                    .is_empty());
                let marking = owner.clone();
                let span = tracing::Span::current();
                brain_blocking::spawn(move || {
                    span.in_scope(|| {
                        marking
                            .hints
                            .mark(&stores, cold_key, SpaceWork::Derivation, 1)
                            .unwrap();
                        let control = stores.get(namespace).unwrap();
                        let txn = control.write_txn().unwrap();
                        for index in 1..stored_hints {
                            let kind = if index == 1 {
                                SpaceWork::Derivation
                            } else {
                                SpaceWork::Links
                            };
                            assert!(work_pending_mark(&txn, stored_space(index), kind, 1).unwrap());
                        }
                        txn.commit().unwrap();
                    });
                })
                .await;

                let mut cursor = None;
                let cold = SpaceDerivationTarget::new(namespace, stored_space(0));
                assert_eq!(
                    owner
                        .clone()
                        .derivation_targets(limit, &mut cursor)
                        .await
                        .unwrap(),
                    [cold]
                );

                encode(&fixture, &owner, &drain, 1, 1).await;
                let fresh = target(&fixture, fixture.first);
                let uncached = SpaceDerivationTarget::new(namespace, stored_space(1));
                let pages = [
                    owner
                        .clone()
                        .derivation_targets(limit, &mut cursor)
                        .await
                        .unwrap(),
                    owner
                        .clone()
                        .derivation_targets(limit, &mut cursor)
                        .await
                        .unwrap(),
                ];
                assert_eq!(
                    pages,
                    [vec![fresh, uncached], vec![fresh]],
                    "{stored_hints} other hints"
                );
                owner.close().await;
            });
        }
    }

    #[test]
    fn derivation_targets_pages_durable_hints() {
        use brain_metadata::{work_pending_mark, SpaceWork};

        for raw_row_count in [5_u8, 65] {
            let fixture = Fixture::new();
            run_on_shard(move || async move {
                let (owner, _drain) = fixture.owner();
                let namespace = fixture.namespace;
                let space = |index| {
                    let mut bytes = [42; 16];
                    bytes[15] = index;
                    SpaceId::from(bytes)
                };
                let target = |index| SpaceDerivationTarget::new(namespace, space(index));
                let mark = |first, last| {
                    let stores = fixture.stores.clone();
                    let span = tracing::Span::current();
                    brain_blocking::spawn(move || {
                        span.in_scope(|| {
                            let control = stores.get(namespace).unwrap();
                            let txn = control.write_txn().unwrap();
                            for index in first..=last {
                                let kind = if index <= 4 || index == raw_row_count {
                                    SpaceWork::Derivation
                                } else {
                                    SpaceWork::Links
                                };
                                assert!(work_pending_mark(&txn, space(index), kind, 1).unwrap());
                            }
                            txn.commit().unwrap();
                        });
                    })
                };

                let limit = NonZeroUsize::new(4).unwrap();
                assert!(owner
                    .clone()
                    .derivation_targets(limit, &mut None)
                    .await
                    .unwrap()
                    .is_empty());
                mark(1, raw_row_count - 1).await;
                let mut cursor = None;
                for index in 1..=raw_row_count {
                    let page = owner
                        .clone()
                        .derivation_targets(limit, &mut cursor)
                        .await
                        .unwrap();
                    assert_eq!(
                        cursor,
                        Some((namespace, Some(space(index)))),
                        "raw row {index} of {raw_row_count}"
                    );
                    if index <= 4 || index == raw_row_count {
                        assert_eq!(page, [target(index)]);
                    } else {
                        assert!(page.is_empty(), "links-only row {index}");
                    }

                    if index == 1 {
                        mark(raw_row_count, raw_row_count).await;
                        let final_key = SlotKey::new(namespace, space(raw_row_count)).unwrap();
                        assert!(!owner
                            .hints
                            .list(SpaceWork::Derivation)
                            .spaces()
                            .contains(&final_key));
                    }
                }

                assert!(owner
                    .clone()
                    .derivation_targets(limit, &mut cursor)
                    .await
                    .unwrap()
                    .is_empty());
                assert_eq!(cursor, Some((namespace, None)));
                for _ in 0..2 {
                    assert!(owner
                        .clone()
                        .derivation_targets(limit, &mut cursor)
                        .await
                        .unwrap()
                        .is_empty());
                    if cursor.is_none() {
                        break;
                    }
                }
                assert_eq!(cursor, None, "exhaustion resets the sweep");
                assert_eq!(
                    owner
                        .clone()
                        .derivation_targets(limit, &mut cursor)
                        .await
                        .unwrap(),
                    [target(1)]
                );
                assert_eq!(cursor, Some((namespace, Some(space(1)))));

                mark(0, 0).await;
                let mut wrapped = false;
                let mut found = false;
                for _ in 0..2 * (usize::from(raw_row_count) + 3) {
                    let page = owner
                        .clone()
                        .derivation_targets(limit, &mut cursor)
                        .await
                        .unwrap();
                    if page.contains(&target(0)) {
                        assert!(wrapped, "a hint behind the cursor is discovered after wrap");
                        found = true;
                        break;
                    }
                    wrapped |= cursor.is_none();
                }
                assert!(
                    found,
                    "a hint behind the cursor must be found within the sweep bound"
                );
                owner.close().await;
            });
        }
    }

    #[test]
    fn derivation_durable_turn_reaches_a_third_hinted_space() {
        use brain_metadata::SpaceWork;

        let fixture = Fixture::new();
        run_on_shard(move || async move {
            let (owner, _drain) = fixture.owner();
            let namespace = fixture.namespace;
            let stores = fixture.stores.clone();
            let space = |index| {
                let mut bytes = [1; 16];
                bytes[15] = index;
                SpaceId::from(bytes)
            };
            let marking = owner.clone();
            let span = tracing::Span::current();
            brain_blocking::spawn(move || {
                span.in_scope(|| {
                    for index in [0_u8, 1, 9] {
                        let key = SlotKey::new(namespace, space(index)).unwrap();
                        marking
                            .hints
                            .mark(&stores, key, SpaceWork::Derivation, 1)
                            .unwrap();
                    }
                });
            })
            .await;
            let limit = NonZeroUsize::MIN.saturating_add(1);
            let late = SpaceDerivationTarget::new(namespace, space(9));
            let mut cursor = None;
            let mut seen = false;
            for _ in 0..3 {
                let page = owner
                    .clone()
                    .derivation_targets(limit, &mut cursor)
                    .await
                    .unwrap();
                seen |= page.contains(&late);
            }
            assert!(
                seen,
                "the third marked space was absent from all three calls"
            );
            owner.close().await;
        });
    }

    #[test]
    fn derivation_restart_backlog_listed_every_cycle() {
        let fixture = Fixture::new();
        run_on_shard(move || async move {
            let (owner, drain) = fixture.owner();
            for slot in 1..=3 {
                encode(&fixture, &owner, &drain, slot, slot).await;
            }
            owner.close().await;
            let (reopened, _drain) = fixture.owner();
            let first = target(&fixture, fixture.first);
            let limit = NonZeroUsize::new(2).unwrap();
            let mut cursor = None;
            let mut hits = Vec::new();
            for _ in 1..=6 {
                let page = reopened
                    .clone()
                    .derivation_targets(limit, &mut cursor)
                    .await
                    .unwrap();
                hits.push(page.contains(&first));
            }
            assert_eq!(
                hits, [true; 6],
                "a backlogged space after restart is listed every cycle"
            );
            reopened.close().await;
        });
    }

    #[test]
    fn derivation_backlog_counts_queued_memories_through_restart() {
        let fixture = Fixture::with_assertion_schema();
        run_on_shard(move || async move {
            let (owner, drain) = fixture.owner();
            assert_eq!(owner.derivation_backlog().depth(), 0);
            encode(&fixture, &owner, &drain, 1, 2).await;
            encode(&fixture, &owner, &drain, 2, 3).await;
            assert_eq!(owner.derivation_backlog().depth(), 2);
            owner.close().await;

            let (reopened, drain) = fixture.owner();
            assert_eq!(reopened.derivation_backlog().depth(), 0);
            reopened.rebuild_derivation_backlog().await;
            assert_eq!(reopened.derivation_backlog().depth(), 2);
            assert!(reopened.derivation_backlog().complete());

            let first = target(&fixture, fixture.first);
            let commit = glommio::spawn_local(reopened.clone().commit_derivations(
                first,
                vec![
                        AssertionFixture::ORGANIZATION
                            .load(&reopened, first, fixture.memory(1))
                            .await,
                    ],
                brain_workers::workers::CommitGate::default(),
            ));
            let message = drain.recv_async().await.unwrap();
            deliver(message, &reopened, Lsn(4));
            commit.await.unwrap();
            assert_eq!(reopened.derivation_backlog().depth(), 1);
            reopened.close().await;
        });
    }

    #[test]
    fn derivation_of_entity_create_is_idempotent_and_read_back() {
        let fixture = Fixture::with_fixture_vocabulary();
        run_on_shard(move || async move {
            let (owner, drain) = fixture.owner();
            let caller = subject_caller(&fixture, fixture.first);
            let concept = organization_type(&owner, &caller).await;
            let create = |name: &str| {
                RequestBody::EntityCreate(brain_protocol::EntityCreateRequest {
                    entity_type_id: concept,
                    canonical_name: name.into(),
                    aliases: Vec::new(),
                    attributes_blob: Vec::new(),
                    session_id: 0,
                    act_as: None,
                })
            };
            let write = glommio::spawn_local(owner.clone().write_graph(
                caller.clone().with_operation_key([4; 16]),
                create("Bob Smith"),
            ));
            let message = drain.recv_async().await.unwrap();
            deliver(message, &owner, Lsn(1));
            let ResponseBody::EntityCreate(created) = write.await.unwrap() else {
                panic!("ENTITY_CREATE answers an entity id");
            };
            let ResponseBody::EntityCreate(repeat) = owner
                .clone()
                .write_graph(
                    caller.clone().with_operation_key([4; 16]),
                    create("Bob Smith"),
                )
                .await
                .unwrap()
            else {
                panic!("a repeated ENTITY_CREATE answers an entity id");
            };
            assert_eq!(repeat.entity_id, created.entity_id);
            assert!(matches!(
                owner
                    .clone()
                    .write_graph(caller.clone().with_operation_key([4; 16]), create("Alice"))
                    .await,
                Err(OpError::Conflict(_))
            ));
            assert!(matches!(drain.try_recv(), Err(flume::TryRecvError::Empty)));
            let names = entity_names(&owner, &caller, concept).await;
            assert_eq!(
                names,
                [(EntityId::from(created.entity_id), Some("Bob Smith".into()))]
            );
            let sibling = subject_caller(&fixture, fixture.sibling);
            assert!(entity_names(&owner, &sibling, concept).await.is_empty());

            // An entity created with no end user is the tenant's own name.
            let anonymous = fixture.caller(fixture.first, None);
            let write = glommio::spawn_local(owner.clone().write_graph(
                anonymous.clone().with_operation_key([5; 16]),
                create("Carol"),
            ));
            let message = drain.recv_async().await.unwrap();
            deliver(message, &owner, Lsn(2));
            let ResponseBody::EntityCreate(tenant_created) = write.await.unwrap() else {
                panic!("ENTITY_CREATE without a subject answers an entity id");
            };
            let ResponseBody::EntityCreate(tenant_repeat) = owner
                .clone()
                .write_graph(
                    anonymous.clone().with_operation_key([5; 16]),
                    create("Carol"),
                )
                .await
                .unwrap()
            else {
                panic!("a repeated ENTITY_CREATE without a subject answers an entity id");
            };
            assert_eq!(tenant_repeat.entity_id, tenant_created.entity_id);
            assert!(matches!(drain.try_recv(), Err(flume::TryRecvError::Empty)));
            let tenant_names = entity_names(&owner, &anonymous, concept).await;
            assert!(tenant_names.contains(&(
                EntityId::from(tenant_created.entity_id),
                Some("Carol".into())
            )));
            owner.close().await;
        });
    }
}

/// Link batches and entity vectors as background writes of a space.
mod links {
    use super::derivation::{encode, target};
    use super::*;
    use brain_metadata::{
        link_queue, LinkStageOutcome, SimilarLink, SourceLinks, SpaceLinkBatch, SpaceLinkOutcome,
    };
    use brain_storage::wal::payload::SpaceLinkPayload;
    use brain_workers::workers::SpaceDerivationPortError;

    const BATCH: [u8; 16] = [0x4C; 16];

    /// Memory 1 links to memory 2; memory 2 has nothing to link.
    fn batch(fixture: &Fixture, id: [u8; 16], weight: f32) -> SpaceLinkBatch {
        let linked = SourceLinks::new(
            fixture.memory(1),
            LinkStageOutcome::Linked,
            vec![SimilarLink::new(fixture.memory(2), weight).unwrap()],
            LinkStageOutcome::Empty,
        )
        .unwrap();
        let unlinked = SourceLinks::empty(fixture.memory(2)).unwrap();
        SpaceLinkBatch::new(
            fixture.first,
            fixture.namespace,
            id,
            100,
            vec![linked, unlinked],
        )
        .unwrap()
    }

    /// Two encoded memories of one subject at LSNs 1 and 2, both queued for
    /// linking.
    async fn seeded(
        fixture: &Fixture,
        owner: &Arc<SpaceOperations>,
        drain: &flume::Receiver<WalAppendMessage>,
    ) {
        encode(fixture, owner, drain, 1, 1).await;
        encode(fixture, owner, drain, 2, 2).await;
        assert_eq!(
            queued_links(fixture, owner).await,
            [fixture.memory(1), fixture.memory(2)]
        );
    }

    /// Commit `batch` once the background seat a just-answered write held
    /// is free: a lane answers a write before its seat frees.
    async fn commit_when_free(
        owner: &Arc<SpaceOperations>,
        target: SpaceDerivationTarget,
        batch: SpaceLinkBatch,
    ) -> Result<brain_metadata::SpaceLinkApplied, SpaceDerivationPortError> {
        for _ in 0..100 {
            match owner.clone().commit_links(target, batch.clone()).await {
                Err(SpaceDerivationPortError::QueueFull { .. }) => {
                    glommio::timer::sleep(Duration::from_millis(1)).await;
                }
                answered => return answered,
            }
        }
        panic!("the background seat never freed");
    }

    async fn queued_links(fixture: &Fixture, owner: &Arc<SpaceOperations>) -> Vec<MemoryId> {
        let key = SlotKey::new(fixture.namespace, fixture.first.space()).unwrap();
        let read = owner
            .published(key, JobClass::Foreground, None)
            .await
            .unwrap()
            .read()
            .unwrap();
        read.records()
            .with_scoped_snapshot(unavailable, |txn, _| {
                link_queue(txn, 8).map_err(unavailable)
            })
            .unwrap()
    }

    #[test]
    fn links_batch_commits_with_one_wal_record() {
        let fixture = Fixture::new();
        run_on_shard(move || async move {
            let (owner, drain) = fixture.owner();
            seeded(&fixture, &owner, &drain).await;
            let first = target(&fixture, fixture.first);
            let commit = glommio::spawn_local(
                owner
                    .clone()
                    .commit_links(first, batch(&fixture, BATCH, 0.9)),
            );
            let message = drain.recv_async().await.unwrap();
            let [record] = message.records.as_slice() else {
                panic!("a link batch issues one WAL record");
            };
            assert_eq!(record.kind, WalRecordKind::SpaceLink);
            let payload = SpaceLinkPayload::from_wal_record(record).unwrap();
            assert_eq!(payload.identity(), fixture.first);
            assert_eq!(payload.batch(), BATCH);
            assert_eq!(payload.body(), batch(&fixture, BATCH, 0.9).encode_body());
            assert!(matches!(drain.try_recv(), Err(flume::TryRecvError::Empty)));
            deliver(message, &owner, Lsn(3));

            let applied = commit.await.unwrap();
            let SpaceLinkOutcome::Applied(receipt) = applied.outcome() else {
                panic!("a new batch applies: {:?}", applied.outcome());
            };
            assert_eq!(receipt.lsn(), Lsn(3));
            assert_eq!((receipt.sources(), receipt.similar()), (2, 1));
            let settled: Vec<_> = applied
                .settlements()
                .iter()
                .map(|s| (s.source(), s.auto(), s.similar_written(), s.is_stale()))
                .collect();
            assert_eq!(
                settled,
                [
                    (fixture.memory(1), LinkStageOutcome::Linked, 1, false),
                    (fixture.memory(2), LinkStageOutcome::Empty, 0, false),
                ]
            );
            assert_eq!(owner.watermark.load(), 3);
            assert!(
                queued_links(&fixture, &owner).await.is_empty(),
                "the batch settles both sources' queue rows"
            );

            // The applied batch answers its receipt again without a record.
            let repeat = commit_when_free(&owner, first, batch(&fixture, BATCH, 0.9))
                .await
                .unwrap();
            assert!(
                matches!(repeat.outcome(), SpaceLinkOutcome::ExactRepeat(r) if r.lsn() == Lsn(3)),
                "{:?}",
                repeat.outcome()
            );
            assert!(matches!(drain.try_recv(), Err(flume::TryRecvError::Empty)));
            let conflict = commit_when_free(&owner, first, batch(&fixture, BATCH, 0.5))
                .await
                .unwrap_err();
            assert!(
                matches!(&conflict, SpaceDerivationPortError::Refused(reason)
                    if reason.contains("different content")),
                "{conflict:?}"
            );
            assert!(matches!(drain.try_recv(), Err(flume::TryRecvError::Empty)));
            owner.close().await;
        });
    }

    #[test]
    fn links_batch_of_another_generation_is_refused_without_a_record() {
        let fixture = Fixture::new();
        run_on_shard(move || async move {
            let (owner, drain) = fixture.owner();
            seeded(&fixture, &owner, &drain).await;
            let sibling = target(&fixture, fixture.sibling);
            let refused = owner
                .clone()
                .commit_links(sibling, batch(&fixture, BATCH, 0.9))
                .await
                .unwrap_err();
            assert!(
                matches!(&refused, SpaceDerivationPortError::Refused(reason)
                    if reason.contains("another generation")),
                "{refused:?}"
            );
            assert!(matches!(drain.try_recv(), Err(flume::TryRecvError::Empty)));
            owner.close().await;
        });
    }

    /// A second derived-index write whose deadline arrives while another
    /// holds the space's background seat is refused with the lane's retry
    /// estimate and never runs.
    #[test]
    fn links_full_queue_gives_queue_full() {
        let fixture = Fixture::new();
        run_on_shard(move || async move {
            let (owner, drain) = fixture.owner();
            seeded(&fixture, &owner, &drain).await;
            let first = target(&fixture, fixture.first);
            let held = glommio::spawn_local(
                owner
                    .clone()
                    .commit_links(first, batch(&fixture, BATCH, 0.9)),
            );
            let message = drain.recv_async().await.unwrap();

            // Each competing write's caller stops waiting now; the held write
            // keeps the seat until its WAL record is delivered below.
            let refused = owner
                .clone()
                .commit_links_by(
                    first,
                    batch(&fixture, [0x4D; 16], 0.9),
                    Some(Instant::now()),
                )
                .await
                .unwrap_err();
            assert!(
                matches!(refused, SpaceDerivationPortError::QueueFull { retry_after_ms } if retry_after_ms > 0),
                "{refused:?}"
            );
            let refused = owner
                .clone()
                .commit_entity_vectors_by(first, Vec::new(), Some(Instant::now()))
                .await
                .unwrap_err();
            assert!(
                matches!(refused, SpaceDerivationPortError::QueueFull { .. }),
                "{refused:?}"
            );
            assert!(matches!(drain.try_recv(), Err(flume::TryRecvError::Empty)));

            deliver(message, &owner, Lsn(3));
            held.await.unwrap();
            let next = {
                let owner = owner.clone();
                let next = batch(&fixture, [0x4D; 16], 0.9);
                glommio::spawn_local(async move { commit_when_free(&owner, first, next).await })
            };
            let message = drain.recv_async().await.unwrap();
            deliver(message, &owner, Lsn(4));
            let applied = next.await.unwrap();
            assert!(
                applied.settlements().iter().all(|s| s.is_stale()),
                "a batch admitted after the seat frees settles its already-linked sources as stale"
            );
            owner.close().await;
        });
    }

    mod entity_vectors {
        use super::*;
        use brain_metadata::{
            entity_embed_queue, entity_vector_rows, EmbedCandidate, EntityVectorSettlement,
            RowScope, SpaceEntityVectorsOutcome,
        };
        use brain_storage::wal::payload::SpaceEntityVectorsPayload;

        const MODEL: [u8; 16] = [0x3C; 16];
        const ENTITY_VECTOR: [f32; brain_core::VECTOR_DIM] = [0.5; brain_core::VECTOR_DIM];

        /// One encoded memory whose derivation created an entity, now queued
        /// for a vector.
        async fn queued_entity(
            fixture: &Fixture,
            owner: &Arc<SpaceOperations>,
            drain: &flume::Receiver<WalAppendMessage>,
        ) -> brain_metadata::EmbedRequest {
            encode(fixture, owner, drain, 1, 2).await;
            let first = target(fixture, fixture.first);
            let member = AssertionFixture::ORGANIZATION
                .load(owner, first, fixture.memory(1))
                .await;
            let commit = glommio::spawn_local(owner.clone().commit_derivations(
                first,
                vec![member],
                brain_workers::workers::CommitGate::default(),
            ));
            let message = drain.recv_async().await.unwrap();
            deliver(message, owner, Lsn(3));
            commit.await.unwrap();
            let [EmbedCandidate::Embed(request)] = &embed_queue(fixture, owner).await[..] else {
                panic!("the derived entity is queued with its spelling");
            };
            assert_eq!(request.spelling(), "Acme Corporation");
            request.clone()
        }

        async fn embed_queue(
            fixture: &Fixture,
            owner: &Arc<SpaceOperations>,
        ) -> Vec<EmbedCandidate> {
            let key = SlotKey::new(fixture.namespace, fixture.first.space()).unwrap();
            let read = owner
                .published(key, JobClass::Foreground, None)
                .await
                .unwrap()
                .read()
                .unwrap();
            read.records()
                .with_scoped_snapshot(unavailable, |txn, _| {
                    entity_embed_queue(txn, read.keys(), 16).map_err(unavailable)
                })
                .unwrap()
        }

        #[test]
        fn entity_vectors_commit_with_one_wal_record_into_the_generation_frames() {
            let fixture = Fixture::with_assertion_schema();
            run_on_shard(move || async move {
                let (owner, drain) = fixture.owner();
                let request = queued_entity(&fixture, &owner, &drain).await;
                let entity = request.entity();
                let entry = request.into_entry(MODEL, &ENTITY_VECTOR).unwrap();
                let first = target(&fixture, fixture.first);
                let commit =
                    glommio::spawn_local(owner.clone().commit_entity_vectors(first, vec![entry]));
                let message = drain.recv_async().await.unwrap();
                let [record] = message.records.as_slice() else {
                    panic!("an entity vector batch issues one WAL record");
                };
                assert_eq!(record.kind, WalRecordKind::SpaceEntityVectors);
                let payload = SpaceEntityVectorsPayload::from_wal_record(record).unwrap();
                assert_eq!(payload.identity(), fixture.first);
                let plaintext: Vec<u8> = ENTITY_VECTOR
                    .iter()
                    .flat_map(|value| value.to_le_bytes())
                    .collect();
                assert!(
                    !payload
                        .body()
                        .windows(64)
                        .any(|window| plaintext.starts_with(window)),
                    "the record carries no plaintext vector"
                );
                assert!(matches!(drain.try_recv(), Err(flume::TryRecvError::Empty)));
                deliver(message, &owner, Lsn(4));

                let applied = commit.await.unwrap();
                let SpaceEntityVectorsOutcome::Applied(receipt) = applied.outcome() else {
                    panic!("a new batch applies: {:?}", applied.outcome());
                };
                assert_eq!(receipt.lsn(), Lsn(4));
                assert_eq!(
                    applied.settlements(),
                    [(entity, EntityVectorSettlement::Stored)]
                );
                assert_eq!(owner.watermark.load(), 4);
                assert!(embed_queue(&fixture, &owner).await.is_empty());
                owner.close().await;

                // A cold open reads the vector from the held generation's frames.
                let control = fixture.stores.get(fixture.namespace).unwrap();
                let (_, mut keystore, ring) = fixture
                    .keys
                    .open_generation_custody_existing(&fixture.paths)
                    .unwrap()
                    .into_parts();
                let selected = select_active_space(
                    &control,
                    fixture.stores.catalog(),
                    fixture.namespace,
                    fixture.first.space(),
                    &mut keystore,
                    &ring,
                    NonZeroU64::MIN,
                )
                .unwrap();
                let PlacementState::Active(evidence) = selected.placement().state() else {
                    panic!("a published space has an active placement");
                };
                let binding = GenerationBindingId::from_bytes(evidence.key_binding()).unwrap();
                let (db, pin) = selected.pin().unwrap().open_clean_pinned(CACHE).unwrap();
                let frames = pin.generation().frame_paths().unwrap();
                let root = GenerationRootKeys::new(fixture.first, &mut keystore, &ring).unwrap();
                let keys = root.entity_keys(binding).unwrap();
                let txn = db.read_txn().unwrap();
                let page = entity_vector_rows(
                    &txn,
                    &frames,
                    RowScope::new(fixture.namespace, fixture.first.space()),
                    &keys,
                    None,
                    8,
                )
                .unwrap();
                let [row] = page.rows.as_slice() else {
                    panic!("one stored vector: {:?}", page.rows);
                };
                assert_eq!((row.entity, row.model_fp), (entity, MODEL));
                assert_eq!(row.vector, ENTITY_VECTOR);
            });
        }

        #[test]
        fn entity_vectors_of_no_entry_are_refused_without_a_record() {
            let fixture = Fixture::new();
            run_on_shard(move || async move {
                let (owner, drain) = fixture.owner();
                encode(&fixture, &owner, &drain, 1, 1).await;
                let refused = owner
                    .clone()
                    .commit_entity_vectors(target(&fixture, fixture.first), Vec::new())
                    .await
                    .unwrap_err();
                assert!(
                    matches!(&refused, SpaceDerivationPortError::Refused(_)),
                    "{refused:?}"
                );
                assert!(matches!(drain.try_recv(), Err(flume::TryRecvError::Empty)));
                owner.close().await;
            });
        }
    }
}

struct TxnForgetHarness {
    fixture: Fixture,
    owner: Arc<SpaceOperations>,
    drain: flume::Receiver<WalAppendMessage>,
    store: Arc<brain_ops::TxnStore>,
    caller: RequestCaller,
    next_lsn: u64,
}

impl TxnForgetHarness {
    fn new() -> Self {
        let fixture = Fixture::new();
        let (owner, drain) = fixture.owner();
        let caller = fixture
            .first_party_caller(fixture.first)
            .with_session_id([0xB1; 16]);
        Self {
            fixture,
            owner,
            drain,
            store: Arc::new(brain_ops::TxnStore::new()),
            caller,
            next_lsn: 1,
        }
    }

    async fn begin(&self, tag: u8) -> ([u8; 16], brain_ops::handlers::txn::TxnAuthority) {
        let transaction_id = [tag; 16];
        self.owner
            .clone()
            .begin_transaction(
                self.caller.clone(),
                brain_protocol::TxnBeginRequest {
                    txn_id: transaction_id,
                    timeout_seconds: 30,
                    act_as: None,
                },
                &self.store,
            )
            .await
            .unwrap();
        let subject = MemorySubject::for_scope(
            self.fixture.namespace,
            self.fixture.first.space(),
            self.caller.mention_subject(),
        )
        .unwrap();
        let authority = brain_ops::handlers::txn::TxnAuthority::new(
            self.fixture.first,
            self.fixture.namespace,
            self.fixture.first.space(),
            self.caller.space_string.clone(),
            subject.map(MemorySubject::subject),
            self.caller.trust_tier(),
            self.caller.connection_id,
        )
        .unwrap();
        (transaction_id, authority)
    }

    fn encode(&self, slot: u64, tag: u8) -> brain_ops::handlers::txn::BufferedEncode {
        let subject = MemorySubject::for_scope(
            self.fixture.namespace,
            self.fixture.first.space(),
            self.caller.mention_subject(),
        )
        .unwrap();
        let memory_id = self.fixture.memory(slot);
        brain_ops::handlers::txn::BufferedEncode {
            source_context: None,
            source: None,
            memory_id,
            metadata: MemoryMetadata::new_active(
                memory_id,
                self.fixture.namespace,
                self.fixture.first.space(),
                SessionId::from(73),
                memory_id.slot(),
                memory_id.version(),
                subject,
                self.caller.trust_tier(),
                MemoryKind::Episodic,
                [tag; 16],
                0.5,
                u32::try_from(TEXT.len()).unwrap(),
                100,
            ),
            text: TEXT.into(),
            vector: VECTOR,
            edges: Vec::new(),
            kind: MemoryKind::Episodic,
            session_id: SessionId::from(73),
            salience_initial: 0.5,
            fingerprint: [tag; 16],
            request_id: [tag; 16],
            request_hash: [tag; 32],
            content_hash: *blake3::hash(TEXT.as_bytes()).as_bytes(),
            space_id: self.fixture.first.space(),
            subject,
            tier: self.caller.trust_tier(),
        }
    }

    fn forget(&self, slot: u64, tag: u8) -> brain_ops::handlers::txn::BufferedForget {
        brain_ops::handlers::txn::BufferedForget {
            memory_id: self.fixture.memory(slot),
            mode: brain_protocol::envelope::request::ForgetMode::Soft,
            request_id: [tag; 16],
            request_hash: [tag; 32],
            created_at_unix_nanos: 200,
            space_id: self.fixture.first.space(),
        }
    }

    /// Commit a transaction whose buffer holds `encodes` then `forgets`,
    /// delivering its WAL record.
    async fn commit_applied(
        &mut self,
        tag: u8,
        encodes: Vec<brain_ops::handlers::txn::BufferedEncode>,
        forgets: Vec<brain_ops::handlers::txn::BufferedForget>,
    ) -> TxnCommitResponse {
        let (transaction_id, authority) = self.begin(tag).await;
        for encode in encodes {
            self.store
                .admit_scoped_encode(transaction_id, &authority, encode)
                .unwrap();
        }
        self.store
            .with_scoped_buffer(transaction_id, &authority, |buffer| {
                for forget in forgets {
                    buffer.push_forget(forget)?;
                }
                Ok(())
            })
            .unwrap();
        let committing = glommio::spawn_local(self.owner.clone().commit_transaction(
            self.caller.clone(),
            transaction_id,
            Arc::clone(&self.store),
        ));
        let message = self.drain.recv_async().await.unwrap();
        deliver(message, &self.owner, Lsn(self.next_lsn));
        self.next_lsn += 1;
        committing.await.unwrap()
    }
}

#[test]
fn memories_source_buffered_attribution() {
    use brain_metadata::api_keys::KeyId;
    use brain_metadata::tables::memory_source::get_memory_source;
    use brain_ops::handlers::encode::ValidatedNativeEncode;
    use brain_protocol::ops::memory::ClientRequestId;

    run_on_shard(move || async move {
        let mut harness = TxnForgetHarness::new();
        let identity = harness.fixture.first;
        let namespace = harness.fixture.namespace;
        let transaction_tag = 0xC1;
        let key_id = KeyId::derive(&[0xC2; 32]);
        harness.caller = harness
            .caller
            .clone()
            .with_key_id(key_id)
            .with_operation_key([0xC3; 16])
            .with_client_request_id(Some(
                ClientRequestId::try_from("commit-request".to_owned()).unwrap(),
            ));
        let embedder = Arc::new(NativeFixtureEmbedder::default());
        let context = brain_planner::PlannerContext::default();
        let mut encodes = Vec::new();
        let mut expected = Vec::new();

        for (slot, tag, client_id) in [(81, 0xC4, "first-encode"), (82, 0xC5, "second-encode")] {
            let client_id = ClientRequestId::try_from(client_id.to_owned()).unwrap();
            let caller = harness
                .caller
                .clone()
                .with_operation_key([tag; 16])
                .with_client_request_id(Some(client_id.clone()));
            let request = EncodeRequest {
                source_context: None,
                text: format!("Buffered memory {slot}"),
                session_id: 73,
                txn_id: Some([transaction_tag; 16]),
                act_as: None,
                wait: WaitMode::Ack,
                allow_duplicates: true,
            };
            let memory = harness.fixture.memory(slot);
            let encode = ValidatedNativeEncode::new(request, &caller, &context)
                .unwrap()
                .prepare(namespace, identity, embedder.clone())
                .unwrap()
                .into_buffered_encode(memory, VECTOR, 100)
                .unwrap();
            expected.push((
                memory,
                encode.subject.map(MemorySubject::subject),
                client_id,
            ));
            encodes.push(encode);
        }

        let committed = harness
            .commit_applied(transaction_tag, encodes, Vec::new())
            .await;
        assert_eq!(committed.operations_applied, 2);
        harness.owner.close().await;
        harness.fixture.stored(identity, |records, keys, binding| {
            records
                .with_scoped_snapshot(unavailable, |txn, scope| {
                    for (memory, subject, client_id) in expected {
                        let key = keys.replay_payload_key(binding, subject).unwrap();
                        let source = get_memory_source(txn, Some(&key), scope, memory)
                            .unwrap()
                            .expect("committed ENCODE source");
                        assert_eq!(source.client_request_id.as_ref(), Some(&client_id));
                        assert!(source.key_id.as_ref() == Some(key_id.as_bytes()));
                    }
                    Ok(())
                })
                .unwrap();
        });
    });
}

#[test]
fn txn_forget_stale_target_is_dropped() {
    use brain_storage::wal::payload::SpaceTransactionOperationPayload;

    run_on_shard(move || async move {
        let mut harness = TxnForgetHarness::new();
        let seeded = harness
            .commit_applied(
                0xB2,
                vec![harness.encode(81, 0xB3), harness.encode(82, 0xB4)],
                Vec::new(),
            )
            .await;
        assert_eq!(seeded.operations_applied, 2);

        let (transaction_id, authority) = harness.begin(0xB5).await;
        harness
            .store
            .with_scoped_buffer(transaction_id, &authority, |buffer| {
                buffer.push_forget(harness.forget(81, 0xB6))?;
                buffer.push_forget(harness.forget(82, 0xB7))?;
                Ok(())
            })
            .unwrap();
        let racing = harness
            .commit_applied(0xB8, Vec::new(), vec![harness.forget(81, 0xB9)])
            .await;
        assert_eq!(racing.operations_applied, 1);

        let committing = glommio::spawn_local(harness.owner.clone().commit_transaction(
            harness.caller.clone(),
            transaction_id,
            Arc::clone(&harness.store),
        ));
        let message = harness.drain.recv_async().await.unwrap();
        let payload = brain_storage::wal::payload::SpaceTransactionPayload::decode(
            &message.records[0].payload,
        )
        .unwrap();
        assert_eq!(
            payload.members().len(),
            1,
            "the forgotten target is dropped"
        );
        let SpaceTransactionOperationPayload::Forget(forget) = payload.members()[0].payload()
        else {
            panic!("the surviving member must be a FORGET");
        };
        assert_eq!(forget.memory_id, harness.fixture.memory(82));
        deliver(message, &harness.owner, Lsn(harness.next_lsn));
        assert_eq!(committing.await.unwrap().operations_applied, 1);
        harness.owner.close().await;
    });
}

#[test]
fn txn_forget_missing_target_refuses_commit() {
    run_on_shard(move || async move {
        let harness = TxnForgetHarness::new();
        let (transaction_id, authority) = harness.begin(0xC1).await;
        harness
            .store
            .with_scoped_buffer(transaction_id, &authority, |buffer| {
                buffer.push_forget(harness.forget(91, 0xC2))
            })
            .unwrap();

        let refused = harness
            .owner
            .clone()
            .commit_transaction(
                harness.caller.clone(),
                transaction_id,
                Arc::clone(&harness.store),
            )
            .await;
        assert!(matches!(
            refused,
            Err(OpError::NotFound { what: "memory", .. })
        ));
        assert!(
            harness.drain.try_recv().is_err(),
            "refusal must precede WAL append"
        );
        assert_eq!(
            harness
                .store
                .with_scoped_buffer(transaction_id, &authority, |buffer| Ok(buffer.ops_count()))
                .unwrap(),
            1,
            "a refused commit restores the buffer"
        );
        harness.owner.close().await;
    });
}

#[test]
fn txn_forget_all_members_dropped() {
    run_on_shard(move || async move {
        let mut harness = TxnForgetHarness::new();
        harness
            .commit_applied(0xD1, vec![harness.encode(95, 0xD2)], Vec::new())
            .await;
        let (transaction_id, authority) = harness.begin(0xD3).await;
        harness
            .store
            .with_scoped_buffer(transaction_id, &authority, |buffer| {
                buffer.push_forget(harness.forget(95, 0xD4))
            })
            .unwrap();
        harness
            .commit_applied(0xD5, Vec::new(), vec![harness.forget(95, 0xD6)])
            .await;

        let committing = glommio::spawn_local(harness.owner.clone().commit_transaction(
            harness.caller.clone(),
            transaction_id,
            Arc::clone(&harness.store),
        ));
        let message = harness.drain.recv_async().await.unwrap();
        let [record] = message.records.as_slice() else {
            panic!("an all-dropped commit appends exactly one frame");
        };
        assert_eq!(record.kind, WalRecordKind::SpaceTransaction);
        let payload =
            brain_storage::wal::payload::SpaceTransactionPayload::decode(&record.payload).unwrap();
        assert!(
            payload.members().is_empty(),
            "an all-dropped commit appends a zero-member frame"
        );
        deliver(message, &harness.owner, Lsn(harness.next_lsn));
        let committed = committing.await.unwrap();
        assert_eq!(committed.operations_applied, 0);
        assert!(
            harness.drain.try_recv().is_err(),
            "an all-dropped commit appends exactly one frame"
        );
        harness.owner.close().await;
    });
}

/// Session rows across every metadata store under a shard root: the shard's
/// own and each namespace's.
fn metadata_session_rows(dir: &std::path::Path) -> u64 {
    use redb::{ReadableDatabase, ReadableTableMetadata};
    let mut rows = 0;
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            rows += metadata_session_rows(&path);
        } else if path.file_name().is_some_and(|name| name == "metadata.redb") {
            let db = redb::Database::open(&path).unwrap();
            let txn = db.begin_read().unwrap();
            rows += match txn.open_table(brain_metadata::tables::session::SESSIONS_TABLE) {
                Ok(table) => table.len().unwrap(),
                Err(redb::TableError::TableDoesNotExist(_)) => 0,
                Err(error) => panic!("{error}"),
            };
        }
    }
    rows
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn native_reasoning_walk_is_scoped_and_excludes_erased_evidence() {
    use super::super::ShardSpawnConfig;
    use brain_metadata::api_keys::bits::{ENCODE, LINK, RECALL};
    use brain_ops::DispatchOutcome;
    use brain_protocol::envelope::request::{
        EdgeKindWire, ObservationInput, PlanBudget, PlanRequest, PlanState, ReasonRequest,
    };
    use brain_protocol::ops::memory::LinkRequest;
    use brain_protocol::{RequestBody, ResponseBody};

    let fixture = Fixture::new();
    let caller = |identity: SpaceIdentity| {
        RequestCaller::from_scope(
            identity.space(),
            [7; 16],
            [8; 16],
            NAMESPACE.into(),
            ENCODE | LINK | RECALL,
        )
    };
    let first_caller = caller(fixture.first);
    let other_caller = caller(fixture.sibling);
    let subject = SubjectId::from_bytes([0x73; 16]);
    let evidence_caller = first_caller.clone().delegated(Some(subject));
    let Fixture {
        _root: root,
        stores,
        keys,
        namespace,
        first,
        ..
    } = fixture;
    drop(stores);
    let config = ShardSpawnConfig::new(root.path(), Arc::new(NativeFixtureEmbedder::default()))
        .with_fixture_key_sources()
        .with_generation_custody(Some(keys))
        .with_fixture_extractor_drain_disabled();
    let (handle, joiner) = spawn_fixture_shard(config).unwrap();
    let send = |request, caller: &RequestCaller| {
        handle.dispatch_op(request, caller.clone(), tracing::Span::none())
    };
    let encode = |text: &str| {
        RequestBody::Encode(EncodeRequest {
            source_context: Some(source_context_at(81)),
            text: text.to_owned(),
            session_id: 9,
            txn_id: None,
            act_as: None,
            wait: WaitMode::Ack,
            allow_duplicates: false,
        })
    };
    let mut ids = Vec::new();
    for (text, caller) in [
        ("start", &first_caller),
        ("middle", &first_caller),
        ("evidence", &evidence_caller),
        ("foreign", &other_caller),
    ] {
        let DispatchOutcome::Single(ResponseBody::Encode(answer)) =
            send(encode(text), caller).await.unwrap()
        else {
            panic!("expected ENCODE acknowledgement");
        };
        ids.push(answer.memory_id);
    }
    let [start, middle, evidence, foreign] = ids.try_into().expect("four fixture ids");
    for kind in [EdgeKindWire::Caused, EdgeKindWire::Supports] {
        for (source, target) in [(start, middle), (middle, evidence)] {
            let result = send(
                RequestBody::Link(LinkRequest {
                    source,
                    target,
                    kind,
                    weight: 1.0,
                    txn_id: None,
                    act_as: None,
                }),
                &first_caller,
            )
            .await
            .unwrap();
            assert!(matches!(
                result,
                DispatchOutcome::Single(ResponseBody::Link(_))
            ));
        }
    }

    let plan = |goal, max_steps| {
        RequestBody::Plan(PlanRequest {
            start: PlanState::ByMemoryId(start),
            goal: PlanState::ByMemoryId(goal),
            budget: PlanBudget {
                max_steps,
                max_wall_time_ms: 1_000,
                max_branches_explored: 8,
            },
            strategy_hint: None,
            session_filter: None,
            txn_id: None,
            trace: true,
            act_as: None,
        })
    };
    let reason = |base, depth| {
        RequestBody::Reason(ReasonRequest {
            observation: ObservationInput::ByMemoryId(base),
            depth,
            confidence_threshold: 0.0,
            session_filter: None,
            max_inferences: 8,
            budget_wall_time_ms: 1_000,
            txn_id: None,
            trace: true,
            act_as: None,
        })
    };
    let DispatchOutcome::Stream(frames) = send(plan(evidence, 2), &first_caller).await.unwrap()
    else {
        panic!("expected PLAN stream");
    };
    let [ResponseBody::Plan(path), ResponseBody::Plan(terminal)] = frames.as_slice() else {
        panic!("expected path and terminal: {frames:?}");
    };
    assert_eq!(
        path.steps
            .iter()
            .map(|step| step.memory_id)
            .collect::<Vec<_>>(),
        [start, middle, evidence]
    );
    assert!(terminal.is_final);
    for request in [plan(evidence, 1), plan(foreign, 2)] {
        let DispatchOutcome::Stream(frames) = send(request, &first_caller).await.unwrap() else {
            panic!("expected PLAN stream");
        };
        assert!(
            matches!(frames.as_slice(), [ResponseBody::Plan(frame)] if frame.is_final && frame.steps.is_empty())
        );
    }

    for (request, expected) in [
        (reason(start, 2), vec![start, middle, evidence]),
        (reason(start, 1), vec![start, middle]),
        (reason(foreign, 2), vec![]),
    ] {
        let DispatchOutcome::Stream(frames) = send(request, &first_caller).await.unwrap() else {
            panic!("expected REASON stream");
        };
        let [ResponseBody::Reason(step), ResponseBody::Reason(terminal)] = frames.as_slice() else {
            panic!("expected inference and terminal: {frames:?}");
        };
        assert_eq!(step.inferences[0].supporting_memories, expected);
        assert!(terminal.is_final);
    }

    handle
        .erase_space_subject(
            namespace,
            first.space(),
            subject,
            RequestId::from([0x74; 16]),
        )
        .await
        .unwrap();
    let DispatchOutcome::Stream(frames) = send(reason(start, 2), &first_caller).await.unwrap()
    else {
        panic!("expected REASON stream");
    };
    let [ResponseBody::Reason(step), ResponseBody::Reason(terminal)] = frames.as_slice() else {
        panic!("expected inference and terminal: {frames:?}");
    };
    assert_eq!(step.inferences[0].supporting_memories, [start, middle]);
    let trace = terminal.trace.as_ref().unwrap();
    assert!(trace
        .walk
        .considered
        .iter()
        .all(|item| item.memory_id != evidence));
    assert!(trace.scoring.iter().all(|item| item.memory_id != evidence));

    drop(handle);
    tokio::task::spawn_blocking(move || joiner.join())
        .await
        .unwrap()
        .unwrap();
}

/// Whether the space's generation term rows cover every record its store
/// has committed, as a recall reads them.
async fn terms_cover_records(owner: &Arc<SpaceOperations>, key: SlotKey) -> bool {
    let read = owner
        .published(key, JobClass::Foreground, None)
        .await
        .unwrap()
        .read()
        .unwrap();
    read.records()
        .with_scoped_snapshot(unavailable, |txn, scope| {
            let reader = brain_metadata::tables::lexical_postings::GenerationTermReader::at_records_frontier(
                txn,
                scope,
                read.keys(),
                brain_metadata::LexicalAnalyzer::fingerprint(&brain_planner::executor::ProcessLexicalAnalyzer),
            )
            .map_err(unavailable)?;
            Ok::<_, OpError>(reader.is_some())
        })
        .unwrap()
}
