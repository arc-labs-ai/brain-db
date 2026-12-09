use std::{
    num::{NonZeroU64, NonZeroUsize},
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, RwLock,
    },
};

use brain_core::{MemoryId, MemoryKind, NamespaceId, SessionId, SpaceId, SubjectId, TrustTier};
use brain_crypto::{generate_kek, GenerationKeystore, KeyRing, LogSigner, MemoryReplica};
use brain_embed::{Dispatcher, VECTOR_DIM};
use brain_index::{
    IndexParams, RankedItem, SemanticError, SemanticQuery, SemanticRetriever,
    SemanticRetrieverConfig, SemanticScope, SharedHnsw, SpaceVectorSource,
};
use brain_metadata::{
    memory_frames::{append_memory_frame, append_memory_frame_at},
    tables::{
        memory::{MemoryMetadata, MemorySubject, MEMORIES_TABLE},
        memory_payload::{seal, MemoryKeying, MemoryPayloadClass},
        text::TEXTS_TABLE,
    },
    GenerationKeyState, GenerationRootKeys, InMemoryEntityKeys, MetadataDb, PublishedSpaceRecords,
    RowScope, SpacePlacements, SpaceProvisionOutcome, SpacePublicationContinuation,
    StagedSpaceRegistration, SubjectDataKeys,
};
use brain_ops::{test_support, OpsContext};
use brain_planner::executor::{ResidentSpaceRead, ResidentSpaceRecords};
use brain_storage::{layout::SpacePaths, SpaceGenerationPaths};
use redb::ReadableTable;

const NAMESPACE_NAME: &str = "fixture";
const SPACE_NAME: &str = "reasoning";
pub const CUE: &str = "release";
pub const VECTOR: [f32; VECTOR_DIM] = [0.25; VECTOR_DIM];

pub struct PlanReasonSpace {
    ctx: OpsContext,
    anchor: MemoryId,
    evidence: MemoryId,
    sibling: MemoryId,
    missing_frame: MemoryId,
    control: MemoryId,
    subject: SubjectId,
    semantic: Arc<GenerationRetriever>,
    _resident: ResidentSpaceRecords,
    _root: tempfile::TempDir,
}

impl PlanReasonSpace {
    pub fn new(embedder: Arc<dyn Dispatcher>) -> Self {
        let root = tempfile::tempdir().unwrap();
        let shard = Arc::new(MetadataDb::open(root.path().join("metadata.redb")).unwrap());
        let txn = shard.write_txn().unwrap();
        let namespace =
            brain_metadata::namespace::namespace_intern_or_get(&txn, NAMESPACE_NAME, 1).unwrap();
        txn.commit().unwrap();

        let (index, writer) = SharedHnsw::new(IndexParams::default_v1()).unwrap();
        let executor =
            test_support::keyed_executor_for_tests(embedder, index, writer, shard, root.path());
        let catalog = executor.stores.catalog();
        let locator = catalog.lookup(namespace).unwrap();
        let space = SpaceId::derive_from_string(NAMESPACE_NAME, SPACE_NAME);
        let sibling_space = SpaceId::derive_from_string(NAMESPACE_NAME, "sibling");
        let tenant = executor.stores.get(namespace).unwrap();
        let limit = NonZeroU64::MIN;
        let cache = NonZeroUsize::new(1024 * 1024).unwrap();
        SpacePlacements::new(tenant.db(), locator.uuid(), limit)
            .unwrap()
            .initialize()
            .unwrap();
        let ring = KeyRing::new(1, generate_kek().unwrap().as_ref()).unwrap();
        let signer = LogSigner::generate().unwrap();
        let mut custody = GenerationKeystore::create(
            &root.path().join("custody"),
            Arc::new(MemoryReplica::new()),
            signer.verifier(),
        )
        .unwrap();
        let mut publication = SpacePublicationContinuation::new(
            &tenant,
            catalog,
            namespace,
            &mut custody,
            &ring,
            cache,
            limit,
        )
        .unwrap();
        let registration = StagedSpaceRegistration::new(
            locator.uuid(),
            space,
            [4; 16],
            19,
            SPACE_NAME.into(),
            None,
        )
        .unwrap();
        let SpaceProvisionOutcome::Published(receipt) =
            publication.provision_first(registration).unwrap()
        else {
            panic!("fixture generation must be published");
        };
        let placement = publication
            .active_after_publication(receipt)
            .unwrap()
            .placement();
        let identity = placement.intent().identity();
        let paths = SpaceGenerationPaths::new(root.path(), &locator, identity).unwrap();
        let GenerationKeyState::Live(snapshot) =
            GenerationRootKeys::new(identity, &mut custody, &ring)
                .unwrap()
                .lookup_existing()
                .unwrap()
        else {
            panic!("fixture generation must have a live root key");
        };

        let anchor = MemoryId::pack(namespace.raw(), 1, 1);
        let evidence = MemoryId::pack(namespace.raw(), 2, 1);
        let missing_frame = MemoryId::pack(namespace.raw(), 3, 1);
        let sibling = MemoryId::pack(namespace.raw(), 4, 1);
        let control = MemoryId::pack(namespace.raw(), 5, 1);
        let subject = SubjectId::from_bytes([0x51; 16]);
        let mut keys = InMemoryEntityKeys::new([8; 32]);
        keys.mint_subject(subject).unwrap();
        let model = executor.embedder.fingerprint();
        {
            let records = redb::Database::open(paths.records()).unwrap();
            let txn = records.begin_write().unwrap();
            {
                let mut rows = txn.open_table(MEMORIES_TABLE).unwrap();
                for (id, subject) in [
                    (anchor, None),
                    (evidence, Some(subject)),
                    (missing_frame, None),
                ] {
                    rows.insert(id.to_be_bytes(), &row(id, namespace, space, subject, model))
                        .unwrap();
                }
            }
            let frames = SpacePaths {
                root: paths.root().to_path_buf(),
            };
            for id in [anchor, evidence] {
                append_memory_frame_at(
                    &txn,
                    &frames,
                    RowScope::new(namespace, space),
                    &keys,
                    id,
                    &VECTOR,
                )
                .unwrap();
            }
            txn.open_table(MEMORIES_TABLE)
                .unwrap()
                .insert(
                    sibling.to_be_bytes(),
                    &row(sibling, namespace, sibling_space, None, model),
                )
                .unwrap();
            file_cue(
                &txn,
                RowScope::new(namespace, space),
                &row(anchor, namespace, space, None, model),
                &keys,
            );
            txn.commit().unwrap();
        }
        let txn = tenant.write_txn().unwrap();
        let control_row = row(control, namespace, space, None, model);
        txn.open_table(MEMORIES_TABLE)
            .unwrap()
            .insert(control.to_be_bytes(), &control_row)
            .unwrap();
        append_memory_frame(&tenant, &txn, control, &VECTOR).unwrap();
        file_cue(
            &txn,
            RowScope::new(namespace, space),
            &control_row,
            tenant.subject_keys().unwrap(),
        );
        txn.commit().unwrap();

        let pin = PublishedSpaceRecords::pin(&paths, placement, snapshot).unwrap();
        let resident = ResidentSpaceRecords::open(pin, namespace, catalog, cache).unwrap();
        let read = resident.try_read(identity).unwrap();
        let keys = Arc::new(RwLock::new(keys));
        let semantic = Arc::new(GenerationRetriever {
            read,
            keys,
            namespace,
            searches: AtomicUsize::new(0),
        });
        let (lexical, _, graph) = test_support::retrievers_for_tests(
            executor.embedder.clone(),
            executor.index.clone(),
            executor.stores.clone(),
        );
        let executor = executor
            .with_caller_namespace(namespace)
            .with_caller_space(space)
            .with_caller_space_string(SPACE_NAME.into())
            .with_semantic_retriever(semantic.clone());
        let ctx = OpsContext::new(executor, lexical, semantic.clone(), graph);
        Self {
            ctx,
            anchor,
            evidence,
            sibling,
            missing_frame,
            control,
            subject,
            semantic,
            _resident: resident,
            _root: root,
        }
    }

    pub fn context(&self) -> &OpsContext {
        &self.ctx
    }

    pub fn anchor(&self) -> MemoryId {
        self.anchor
    }

    pub fn evidence(&self) -> MemoryId {
        self.evidence
    }

    pub fn sibling(&self) -> MemoryId {
        self.sibling
    }

    pub fn missing_frame(&self) -> MemoryId {
        self.missing_frame
    }

    pub fn control(&self) -> MemoryId {
        self.control
    }

    pub fn searches(&self) -> usize {
        self.semantic.searches.load(Ordering::Relaxed)
    }

    pub fn erase_evidence_key(&self) {
        assert!(self
            .semantic
            .keys
            .write()
            .unwrap()
            .destroy_subject(self.subject));
    }
}

fn row(
    id: MemoryId,
    namespace: NamespaceId,
    space: SpaceId,
    subject: Option<SubjectId>,
    model: [u8; 16],
) -> MemoryMetadata {
    MemoryMetadata::new_active(
        id,
        namespace,
        space,
        SessionId(1),
        id.slot(),
        1,
        subject.map(|subject| MemorySubject::new(subject).unwrap()),
        TrustTier::Observed,
        MemoryKind::Episodic,
        model,
        0.5,
        CUE.len() as u32,
        1,
    )
}

fn file_cue(
    txn: &redb::WriteTransaction,
    scope: RowScope,
    row: &MemoryMetadata,
    keys: &dyn SubjectDataKeys,
) {
    use brain_metadata::LexicalAnalyzer;
    use brain_planner::executor::ProcessLexicalAnalyzer;

    let keying = MemoryKeying::of_row(scope, row).unwrap();
    let sealed = seal(
        Some(keys),
        &keying,
        MemoryPayloadClass::Text,
        CUE.as_bytes(),
    )
    .unwrap();
    txn.open_table(TEXTS_TABLE)
        .unwrap()
        .insert(row.memory_id().to_be_bytes(), sealed)
        .unwrap();
    let key = brain_metadata::ensure_lexical_key(
        txn,
        Some(keys),
        scope.namespace_id,
        scope.space(),
        &ProcessLexicalAnalyzer.stamp(),
    )
    .unwrap();
    let mut terms = Vec::new();
    ProcessLexicalAnalyzer.terms(CUE, &mut terms);
    let digests: Vec<_> = terms.iter().map(|term| key.digest(term)).collect();
    brain_metadata::insert_terms(txn, row.memory_id(), &digests).unwrap();
}

struct GenerationRetriever {
    read: ResidentSpaceRead,
    namespace: NamespaceId,
    searches: AtomicUsize,
    keys: Arc<RwLock<InMemoryEntityKeys>>,
}

impl SemanticRetriever for GenerationRetriever {
    fn retrieve(
        &self,
        _: &SemanticQuery,
        _: SemanticScope,
        config: &SemanticRetrieverConfig,
        _: Option<&dyn SpaceVectorSource>,
    ) -> Result<Vec<RankedItem>, SemanticError> {
        let identity = self.read.identity();
        if config.filters.0.namespace_id != self.namespace.raw()
            || config.filters.0.space_ids != [identity.space()]
        {
            return Err(SemanticError::Internal(
                "fixture search escaped its space".into(),
            ));
        }
        self.searches.fetch_add(1, Ordering::Relaxed);
        Ok(Vec::new())
    }

    fn vector_for(&self, id: MemoryId) -> Result<Option<[f32; VECTOR_DIM]>, SemanticError> {
        self.read.with_scoped_snapshot(
            |error| SemanticError::Internal(error.to_string()),
            |txn, scope| {
                let table = txn
                    .open_table(MEMORIES_TABLE)
                    .map_err(|error| SemanticError::Internal(error.to_string()))?;
                let Some(row) = table
                    .get(id.to_be_bytes())
                    .map_err(|error| SemanticError::Internal(error.to_string()))?
                else {
                    return Ok(None);
                };
                let row = row.value();
                if row.namespace_id != scope.namespace_id
                    || row.space_id_bytes != scope.space_id_bytes
                {
                    return Ok(None);
                }
                let keys = self
                    .keys
                    .read()
                    .map_err(|error| SemanticError::Internal(error.to_string()))?;
                let (vector, _) = self.read.with_frame_reader(txn, 0, |reader| {
                    reader
                        .read(&row, &*keys)
                        .map_err(|_| SemanticError::PayloadUnreadable)
                });
                vector
            },
        )
    }
}
