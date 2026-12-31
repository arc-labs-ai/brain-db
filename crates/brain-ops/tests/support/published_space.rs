use std::{
    cell::Cell,
    num::{NonZeroU64, NonZeroUsize},
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, LazyLock, RwLock,
    },
};

use brain_core::{
    EdgeKind, EdgeKindRef, MemoryId, MemoryKind, NamespaceId, NodeRef, SessionId, SpaceId,
    SubjectId, TrustTier,
};
use brain_crypto::{
    generate_kek, GenerationBindingId, GenerationKeyNames, GenerationKeyReader, GenerationKeystore,
    KeyRing, KeystoreError, LogSigner, MemoryReplica, NameTagMacKey,
};
use brain_embed::{Dispatcher, VECTOR_DIM};
use brain_index::semantic_retriever::SemanticRetrieval;
use brain_index::{
    IndexParams, SemanticError, SemanticQuery, SemanticRetriever, SemanticRetrieverConfig,
    SemanticScope, SharedHnsw, SpaceVectorSource,
};
use brain_metadata::{
    memory_frames::{append_memory_frame, append_memory_frame_at},
    tables::{
        edge::{client_edge_data, link, zero_disambiguator, EDGES_REVERSE_TABLE, EDGES_TABLE},
        memory::{MemoryMetadata, MemorySubject, MemoryVersion, MEMORIES_TABLE},
        memory_payload::{seal, MemoryKeying, MemoryPayloadClass},
        text::TEXTS_TABLE,
    },
    GenerationKeyState, GenerationReadKeys, GenerationRootKeys, InMemoryEntityKeys, MetadataDb,
    PublishedSpaceRecords, RowScope, SpacePlacements, SpaceProvisionOutcome,
    SpacePublicationContinuation, StagedSpaceRegistration, StatementWriteTransaction,
    SubjectDataKeys,
};
use brain_ops::{test_support, OpsContext, RequestCaller};
use brain_planner::executor::{ResidentSpaceRead, ResidentSpaceRecords};
use brain_storage::{layout::SpacePaths, SpaceGenerationPaths};
use redb::ReadableTable;

pub const NAMESPACE_NAME: &str = "fixture";
/// The subject every fixture memory belongs to; the generation holds its
/// payload key, so rows sealed for it open under [`PublishedSpace::read_keys`].
pub const SUBJECT: [u8; 16] = [0x51; 16];

pub struct PublishedSpace {
    namespace: NamespaceId,
    spaces: Vec<FixtureSpace>,
    next_slot: Cell<u64>,
    custody: Arc<FixtureCustody>,
    ring: Arc<KeyRing>,
    signer: LogSigner,
    _root: tempfile::TempDir,
}

struct FixtureSpace {
    name: String,
    id: SpaceId,
    ctx: OpsContext,
    paths: SpaceGenerationPaths,
    semantic: Arc<GenerationRetriever>,
}

pub struct MemorySeed<'a> {
    pub text: &'a str,
    pub kind: MemoryKind,
    pub session: SessionId,
    pub vector: Option<&'a [f32; VECTOR_DIM]>,
    pub subject_keyed: bool,
    pub file_text: bool,
}

struct FixtureCustody(RwLock<GenerationKeystore<Arc<MemoryReplica>>>);

impl GenerationKeyReader for FixtureCustody {
    fn payload_ring(
        &self,
        ring: &KeyRing,
        names: &GenerationKeyNames,
        binding: GenerationBindingId,
        subject: Option<&str>,
    ) -> Result<KeyRing, KeystoreError> {
        self.0
            .read()
            .unwrap()
            .payload_ring(ring, names, binding, subject)
    }

    fn root_generation(
        &self,
        ring: &KeyRing,
        names: &GenerationKeyNames,
        binding: GenerationBindingId,
    ) -> Result<u32, KeystoreError> {
        self.0.read().unwrap().root_generation(ring, names, binding)
    }

    fn name_tag_mac_key(
        &self,
        ring: &KeyRing,
        names: &GenerationKeyNames,
        binding: GenerationBindingId,
        generation: u32,
    ) -> Result<NameTagMacKey, KeystoreError> {
        self.0
            .read()
            .unwrap()
            .name_tag_mac_key(ring, names, binding, generation)
    }
}

impl PublishedSpace {
    pub fn new(embedder: Arc<dyn Dispatcher>, spaces: &[&str]) -> Self {
        Self::publish(embedder, spaces, false)
    }

    pub fn for_reasoning(embedder: Arc<dyn Dispatcher>, spaces: &[&str]) -> Self {
        Self::publish(embedder, spaces, true)
    }

    fn publish(embedder: Arc<dyn Dispatcher>, spaces: &[&str], with_read_keys: bool) -> Self {
        let root = tempfile::tempdir().unwrap();
        let shard = Arc::new(MetadataDb::open(root.path().join("metadata.redb")).unwrap());
        let txn = shard.write_txn().unwrap();
        let namespace =
            brain_metadata::namespace::namespace_intern_or_get(&txn, NAMESPACE_NAME, 1).unwrap();
        txn.commit().unwrap();

        let (index, writer) = SharedHnsw::new(IndexParams::default()).unwrap();
        let executor =
            test_support::keyed_executor_for_tests(embedder, index, writer, shard, root.path());
        let catalog = executor.stores.catalog();
        let locator = catalog.lookup(namespace).unwrap();
        let tenant = executor.stores.get(namespace).unwrap();
        let limit = NonZeroU64::MIN;
        let cache = NonZeroUsize::new(1024 * 1024).unwrap();
        SpacePlacements::new(tenant.db(), locator.uuid(), limit)
            .unwrap()
            .initialize()
            .unwrap();
        let ring = Arc::new(KeyRing::new(1, generate_kek().unwrap().as_ref()).unwrap());
        let signer = LogSigner::generate().unwrap();
        let keystore = GenerationKeystore::create(
            &root.path().join("custody"),
            Arc::new(MemoryReplica::new()),
            signer.verifier(),
        )
        .unwrap();
        let custody = Arc::new(FixtureCustody(RwLock::new(keystore)));
        let (lexical, _, graph) = test_support::retrievers_for_tests(
            executor.embedder.clone(),
            executor.index.clone(),
            executor.stores.clone(),
        );
        let mut published = Vec::with_capacity(spaces.len());
        for (position, &name) in spaces.iter().enumerate() {
            let space = SpaceId::derive_from_string(NAMESPACE_NAME, name);
            let mut keystore = custody.0.write().unwrap();
            let mut publication = SpacePublicationContinuation::new(
                &tenant,
                catalog,
                namespace,
                &mut keystore,
                &ring,
                cache,
                limit,
            )
            .unwrap();
            let registration = StagedSpaceRegistration::new(
                locator.uuid(),
                space,
                ((position as u128) + 4).to_be_bytes(),
                19,
                name.into(),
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
                GenerationRootKeys::new(identity, &mut keystore, &ring)
                    .unwrap()
                    .lookup_existing()
                    .unwrap()
            else {
                panic!("fixture generation must have a live root key");
            };

            let binding = snapshot.binding();
            if with_read_keys {
                let mut root = GenerationRootKeys::new(identity, &mut keystore, &ring).unwrap();
                root.admit_payload_key(binding, None).unwrap();
                root.admit_payload_key(binding, Some(SubjectId::from_bytes(SUBJECT)))
                    .unwrap();
            }
            let pin = PublishedSpaceRecords::pin(&paths, placement, snapshot).unwrap();
            drop(keystore);
            let read_keys = with_read_keys.then(|| {
                Arc::new(
                    GenerationReadKeys::open(
                        identity,
                        binding,
                        ring.clone(),
                        custody.clone(),
                        NonZeroUsize::new(4).unwrap(),
                    )
                    .unwrap(),
                )
            });
            let mut keys = InMemoryEntityKeys::new([8; 32]);
            keys.mint_subject(SubjectId::from_bytes(SUBJECT)).unwrap();

            // Open the resident engine on first read so seeding can use the
            // generation's redb file before the engine takes its file lock.
            let stores = executor.stores.clone();
            let open: OpenRead = Box::new(move || {
                ResidentSpaceRecords::open(pin, namespace, stores.catalog(), cache)
                    .unwrap()
                    .try_read(identity)
                    .unwrap()
            });
            let semantic = Arc::new(GenerationRetriever {
                read: LazyLock::new(open),
                keys: RwLock::new(keys),
                read_keys,
                namespace,
                searches: AtomicUsize::new(0),
            });
            let executor = executor
                .clone()
                .with_caller_namespace(namespace)
                .with_caller_space(space)
                .with_caller_space_string(name.into())
                .with_semantic_retriever(semantic.clone());
            let ctx = OpsContext::new(executor, lexical.clone(), semantic.clone(), graph.clone());
            published.push(FixtureSpace {
                name: name.into(),
                id: space,
                ctx,
                paths,
                semantic,
            });
        }
        Self {
            namespace,
            spaces: published,
            next_slot: Cell::new(1),
            custody,
            ring,
            signer,
            _root: root,
        }
    }

    pub fn context(&self) -> &OpsContext {
        &self.spaces[0].ctx
    }

    pub fn context_for(&self, space: SpaceId) -> &OpsContext {
        &self.entry(space).ctx
    }

    pub fn read(&self, space: SpaceId) -> &ResidentSpaceRead {
        &self.entry(space).semantic.read
    }

    pub fn read_keys(&self, space: SpaceId) -> &Arc<GenerationReadKeys> {
        self.entry(space).semantic.read_keys.as_ref().unwrap()
    }

    pub fn reasoning_db(&self, space: SpaceId) -> MetadataDb {
        MetadataDb::open(self.entry(space).paths.records())
            .unwrap()
            .with_entity_keys(self.read_keys(space).clone())
    }

    /// File `assertion` as `memory`'s admitted write-time assertion over its
    /// whole `text`, sealed for the memory's own subject under the
    /// generation's keys, at the next WAL position, which it takes.
    pub fn seed_assertion(
        &self,
        space: SpaceId,
        memory: MemoryId,
        text: &str,
        assertion: &brain_metadata::test_support::FixtureAssertion<'_>,
    ) {
        brain_metadata::test_support::file_fixture_assertion(
            &self.reasoning_db(space),
            self.read_keys(space).as_ref(),
            self.read_keys(space).identity(),
            memory,
            text,
            assertion,
        );
    }

    pub fn payload_key_loader(
        &self,
        space: SpaceId,
    ) -> impl FnMut(
        Option<SubjectId>,
    )
        -> Result<brain_metadata::GenerationPayloadKey, brain_metadata::GenerationKeyError>
           + Send
           + 'static {
        let keys = self.read_keys(space);
        let identity = keys.identity();
        let binding = keys.binding();
        let custody = self.custody.clone();
        let ring = self.ring.clone();
        move |subject| {
            let mut custody = custody.0.write().unwrap();
            GenerationRootKeys::new(identity, &mut custody, &ring)?
                .replay_payload_key(binding, subject)
        }
    }

    pub fn caller(&self, space: SpaceId, permissions: u32) -> RequestCaller {
        RequestCaller::from_scope(space, [0; 16], SUBJECT, NAMESPACE_NAME.into(), permissions)
            .with_space_string(self.entry(space).name.clone())
    }

    pub fn space(&self, name: &str) -> SpaceId {
        self.spaces
            .iter()
            .find(|space| space.name == name)
            .unwrap()
            .id
    }

    pub fn namespace(&self) -> NamespaceId {
        self.namespace
    }

    /// Seed the generation before its first resident read. Every seeded
    /// memory is published at the next WAL position, as the shard's writer
    /// publishes an admitted write; reads see only published versions.
    pub fn seed_memory(
        &self,
        space: SpaceId,
        text: &str,
        kind: MemoryKind,
        session: SessionId,
        vector: &[f32; VECTOR_DIM],
    ) -> MemoryId {
        self.seed_record(
            space,
            MemorySeed {
                text,
                kind,
                session,
                vector: Some(vector),
                subject_keyed: true,
                file_text: true,
            },
        )
    }

    pub fn seed_link(&self, space: SpaceId, from: MemoryId, to: MemoryId, kind: EdgeKind) {
        let db = redb::Database::open(self.entry(space).paths.records()).unwrap();
        let txn = db.begin_write().unwrap();
        link(
            &mut txn.open_table(EDGES_TABLE).unwrap(),
            &mut txn.open_table(EDGES_REVERSE_TABLE).unwrap(),
            NodeRef::Memory(from),
            EdgeKindRef::Builtin(kind),
            NodeRef::Memory(to),
            zero_disambiguator(),
            &client_edge_data(1.0, 0, 1),
        )
        .unwrap();
        txn.commit().unwrap();
    }

    pub fn erase_subject_key(&self, space: SpaceId, memory: MemoryId) {
        let entry = self.entry(space);
        let row = self.read(space).memory_get(memory).unwrap().unwrap();
        let subject = row.subject().unwrap();
        if let Some(keys) = &entry.semantic.read_keys {
            let mut custody = self.custody.0.write().unwrap();
            GenerationRootKeys::new(keys.identity(), &mut custody, &self.ring)
                .unwrap()
                .destroy_subject_payload(&self.signer, keys.binding(), subject, 1)
                .unwrap();
            keys.forget_subject(subject);
            return;
        }
        assert!(entry
            .semantic
            .keys
            .write()
            .unwrap()
            .destroy_subject(subject));
    }

    pub fn semantic(&self, space: SpaceId) -> Arc<GenerationRetriever> {
        self.entry(space).semantic.clone()
    }

    pub fn seed_record(&self, space: SpaceId, seed: MemorySeed<'_>) -> MemoryId {
        let entry = self.entry(space);
        self.seed_record_with_model(space, seed, entry.ctx.executor.embedder.fingerprint())
    }

    pub fn seed_record_with_model(
        &self,
        space: SpaceId,
        seed: MemorySeed<'_>,
        model: [u8; 16],
    ) -> MemoryId {
        let entry = self.entry(space);
        let id = self.allocate();
        let scope = RowScope::new(self.namespace, space);
        let row = row(
            id,
            self.namespace,
            space,
            seed.subject_keyed.then(|| SubjectId::from_bytes(SUBJECT)),
            model,
            &seed,
        );
        let db = redb::Database::open(entry.paths.records()).unwrap();
        let txn = StatementWriteTransaction::begin(&db, None).unwrap();
        txn.begin_fixture_graph(scope);
        MemoryVersion::write_head(&txn, &mut txn.open_table(MEMORIES_TABLE).unwrap(), &row)
            .unwrap();
        let fixture_keys = entry.semantic.keys.read().unwrap();
        let keys: &dyn SubjectDataKeys = match &entry.semantic.read_keys {
            Some(keys) => keys.as_ref(),
            None => &*fixture_keys,
        };
        if let Some(vector) = seed.vector {
            let paths = SpacePaths {
                root: entry.paths.root().to_path_buf(),
            };
            append_memory_frame_at(&txn, &paths, scope, keys, id, vector).unwrap();
        }
        if seed.file_text {
            file_cue(&txn, scope, &row, keys, seed.text);
        }
        txn.commit_fixture_graph(scope, 1, keys);
        id
    }

    pub fn seed_namespace_control(&self, space: SpaceId, seed: MemorySeed<'_>) -> MemoryId {
        let id = self.allocate();
        let ctx = self.context_for(space);
        let model = ctx.executor.embedder.fingerprint();
        let row = row(id, self.namespace, space, None, model, &seed);
        let tenant = ctx.executor.tenant_store().unwrap();
        let txn = tenant.write_txn().unwrap();
        txn.open_table(MEMORIES_TABLE)
            .unwrap()
            .insert(id.to_be_bytes(), &row)
            .unwrap();
        append_memory_frame(&tenant, &txn, id, seed.vector.unwrap()).unwrap();
        file_cue(
            &txn,
            RowScope::new(self.namespace, space),
            &row,
            &*tenant
                .subject_keys(RowScope::new(self.namespace, space))
                .unwrap(),
            seed.text,
        );
        txn.commit().unwrap();
        id
    }

    fn entry(&self, id: SpaceId) -> &FixtureSpace {
        self.spaces.iter().find(|space| space.id == id).unwrap()
    }

    fn allocate(&self) -> MemoryId {
        let slot = self.next_slot.get();
        self.next_slot.set(slot + 1);
        MemoryId::pack(self.namespace.raw(), slot, 1)
    }
}

/// Register a foreign row scope in one space's records store. A store admits
/// graph rows only for a scope its space registry holds, so a fixture that
/// plants another tenant's rows in the same physical store registers that
/// scope first.
pub fn register_row_scope(txn: &redb::WriteTransaction, scope: RowScope) {
    use brain_metadata::tables::space::{space_key, SpaceMetadata, SPACES_TABLE};

    txn.open_table(SPACES_TABLE)
        .unwrap()
        .insert(
            space_key(scope.namespace_id, scope.space_id_bytes),
            SpaceMetadata::new(1, "org:foreign".into(), None),
        )
        .unwrap();
}

fn row(
    id: MemoryId,
    namespace: NamespaceId,
    space: SpaceId,
    subject: Option<SubjectId>,
    model: [u8; 16],
    seed: &MemorySeed<'_>,
) -> MemoryMetadata {
    MemoryMetadata::new_active(
        id,
        namespace,
        space,
        seed.session,
        id.slot(),
        1,
        subject.map(|subject| MemorySubject::new(subject).unwrap()),
        TrustTier::Observed,
        seed.kind,
        model,
        0.5,
        seed.text.len() as u32,
        1,
    )
}

fn file_cue(
    txn: &redb::WriteTransaction,
    scope: RowScope,
    row: &MemoryMetadata,
    keys: &dyn SubjectDataKeys,
    text: &str,
) {
    use brain_metadata::LexicalAnalyzer;
    use brain_planner::executor::ProcessLexicalAnalyzer;

    let keying = MemoryKeying::of_row(scope, row).unwrap();
    let sealed = seal(
        Some(keys),
        &keying,
        MemoryPayloadClass::Text,
        text.as_bytes(),
    )
    .unwrap();
    txn.open_table(TEXTS_TABLE)
        .unwrap()
        .insert(row.memory_id().to_be_bytes(), sealed)
        .unwrap();
    let key =
        brain_metadata::ensure_lexical_key(txn, Some(keys), scope.namespace_id, scope.space())
            .unwrap();
    let mut terms = Vec::new();
    ProcessLexicalAnalyzer.terms(text, &mut terms);
    let digests: Vec<_> = terms.iter().map(|term| key.digest(term)).collect();
    brain_metadata::insert_terms(txn, row.memory_id(), &digests).unwrap();
}

type OpenRead = Box<dyn FnOnce() -> ResidentSpaceRead + Send + Sync>;

pub struct GenerationRetriever {
    pub read: LazyLock<ResidentSpaceRead, OpenRead>,
    pub namespace: NamespaceId,
    pub searches: AtomicUsize,
    keys: RwLock<InMemoryEntityKeys>,
    read_keys: Option<Arc<GenerationReadKeys>>,
}

impl SemanticRetriever for GenerationRetriever {
    fn retrieve(
        &self,
        _: &SemanticQuery,
        _: SemanticScope,
        config: &SemanticRetrieverConfig,
        _: Option<&dyn SpaceVectorSource>,
    ) -> Result<SemanticRetrieval, SemanticError> {
        let identity = self.read.identity();
        if config.filters.0.namespace_id != self.namespace.raw()
            || config.filters.0.space_ids != [identity.space()]
        {
            return Err(SemanticError::Internal(
                "fixture search escaped its space".into(),
            ));
        }
        self.searches.fetch_add(1, Ordering::Relaxed);
        Ok(SemanticRetrieval::default())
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
                let fixture_keys = self
                    .keys
                    .read()
                    .map_err(|error| SemanticError::Internal(error.to_string()))?;
                let keys: &dyn SubjectDataKeys = match &self.read_keys {
                    Some(keys) => keys.as_ref(),
                    None => &*fixture_keys,
                };
                let (vector, _) = self.read.with_frame_reader(txn, 0, |reader| {
                    reader
                        .read(&row, keys)
                        .map_err(|_| SemanticError::PayloadUnreadable)
                });
                vector
            },
        )
    }
}

/// Commit `document` as the exact space's schema in its records store at the
/// next WAL position, so the claims a fixture writes name declared predicates.
pub fn declare_space_schema(
    records: &redb::Database,
    identity: brain_storage::SpaceIdentity,
    namespace: brain_core::NamespaceId,
    document: &str,
) {
    use brain_metadata::space_schema::{
        commit_space_schema, SpaceSchemaDecls, SpaceSchemaMode, SpaceSchemaOrigin,
        SpaceSchemaRequest,
    };
    let schema = brain_protocol::schema::parse_schema(document).unwrap();
    let decls =
        SpaceSchemaDecls::from_schema(brain_protocol::schema::validate(&schema).unwrap()).unwrap();
    let origin = SpaceSchemaOrigin {
        identity,
        namespace,
        request_id: brain_core::RequestId::from([0xD5; 16]),
        request_digest: [0xD5; 32],
        at_unix_nanos: 1,
    };
    let request = SpaceSchemaRequest::new(origin, SpaceSchemaMode::Merge(decls), 1).unwrap();
    let txn = brain_metadata::StatementWriteTransaction::begin(records, None).unwrap();
    let position = txn
        .next_fixture_position(brain_metadata::RowScope::new(namespace, identity.space()))
        .unwrap();
    commit_space_schema(txn, &request, position).unwrap();
}
