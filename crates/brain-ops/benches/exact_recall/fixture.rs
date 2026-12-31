//! A published exact-space generation seeded with deterministic text rows.

use std::cell::Cell;
use std::collections::BTreeSet;
use std::num::{NonZeroU64, NonZeroUsize};
use std::sync::{Arc, RwLock};

use brain_core::truth::Polarity;
use brain_core::{
    EntityId, EvidenceEntry, EvidenceRef, ExtractorId, MemoryId, MemoryKind, NamespaceId,
    RequestId, Salience, SessionId, SourceGroup, SpaceId, Statement, StatementId, StatementKind,
    StatementObject, StatementValue, SubjectId, SubjectRef, TrustTier, TxnId, WriterChannel,
    VECTOR_DIM,
};
use brain_crypto::{
    generate_kek, GenerationBindingId, GenerationKeyNames, GenerationKeyReader, GenerationKeystore,
    KeyRing, KeystoreError, LogSigner, MemoryReplica, NameTagMacKey,
};
use brain_index::lexical_terms;
use brain_metadata::memory_frames::MemoryFrameSink;
use brain_metadata::schema::predicate::{predicate_intern, ObjectConstraint};
use brain_metadata::tables::memory::MemorySubject;
use brain_metadata::{
    commit_space_memory_vectors, entity_put, DeclScope, GenerationKeyError, GenerationKeyState,
    GenerationPayloadKey, GenerationReadKeys, GenerationRootKeys, LexicalIndexing,
    MemoryVectorEntry, MemoryVectorSettlement, MentionWrite, MetadataDb, PublishedSpaceRecords,
    RowScope, SpaceMemoryVectors, SpacePlacement, SpacePlacements, SpaceProvisionOutcome,
    SpacePublicationContinuation, StagedSpaceRegistration, SubjectDataKeys,
    MAX_MEMORY_VECTORS_PER_RECORD,
};
use brain_ops::write::{Phase, SpaceEncodeIntent, Write, WriteId};
use brain_planner::executor::{
    ProcessLexicalAnalyzer, ResidentSpaceRead, ResidentSpaceRecords, ResidentSpaceWrite,
};
use brain_storage::wal::payload::{SpaceEncodePayload, SpaceTransactionPayload};
use brain_storage::wal::Lsn;
use brain_storage::{NamespaceCatalog, SpaceGenerationPaths, SpaceIdentity};
use tempfile::TempDir;

const NAMESPACE: u32 = 7;
/// The term every RECALL cue searches for.
pub const CUE: &str = "needle";
pub const SUBJECT_NAME: &str = "Arden";
/// Rows per seeding transaction.
const BATCH_ROWS: u64 = 1_000;
/// A row carries at most this many distinct lexical terms.
const MAX_TERMS_PER_ROW: usize = 8;
/// Seeded text never exceeds this many bytes in total.
const MAX_TEXT_BYTES: u64 = 64 * 1024 * 1024;

const CACHE_BYTES: usize = 1024 * 1024;
const VOCABULARY: u64 = 17_576;
const FILLER_WORDS: u64 = 5;
const RECORDED_AT: u64 = 1_020;
const WITNESS_SLOT: u64 = 1;
const WITNESS_SUBJECT: SubjectId = SubjectId::from_bytes([1; 16]);
const INTEREST: &str = "needle felting";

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

pub fn unit_vector() -> [f32; VECTOR_DIM] {
    let mut vector = [0.0; VECTOR_DIM];
    vector[0] = 1.0;
    vector
}

/// The record time of the row at `slot`.
fn ingested_at(slot: u64) -> u64 {
    RECORDED_AT + slot
}

fn memory_id(slot: u64) -> MemoryId {
    MemoryId::pack(NAMESPACE, slot, 1)
}

/// The share of rows whose text holds the cue term.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum CueShare {
    /// Every 25th row, and the witness row: 4%.
    Sparse,
    /// Every second row, and the witness row: 50%.
    Half,
}

impl CueShare {
    fn every(self) -> u64 {
        match self {
            Self::Sparse => 25,
            Self::Half => 2,
        }
    }
}

fn has_cue(slot: u64, share: CueShare) -> bool {
    slot == WITNESS_SLOT || slot.is_multiple_of(share.every())
}

fn filler_word(slot: u64, position: u64) -> String {
    let mut index = slot
        .wrapping_mul(2_654_435_761)
        .wrapping_add(position.wrapping_mul(40_503))
        % VOCABULARY;
    let mut word = String::from("qx");
    for _ in 0..3 {
        word.push(char::from(b'a' + u8::try_from(index % 26).unwrap()));
        index /= 26;
    }
    word
}

/// Deterministic text for one row: the cue on the rows `share` names, filler
/// words on every row.
fn row_text(slot: u64, share: CueShare) -> String {
    let mut words = Vec::new();
    if has_cue(slot, share) {
        words.push(CUE.to_owned());
    }
    words.extend((0..FILLER_WORDS).map(|position| filler_word(slot, position)));
    words.join(" ")
}

#[derive(Clone, Copy)]
enum Corpus {
    Lexical,
    Hybrid,
    Structured,
}

/// The rows one generation is seeded with.
#[derive(Clone, Copy)]
struct Seeding {
    rows: u64,
    corpus: Corpus,
    share: CueShare,
}

/// A generation holding `rows` memories, opened as a resident ready for RECALL.
pub struct SeededSpace {
    resident: ResidentSpaceRecords,
    read_keys: Arc<GenerationReadKeys>,
    custody: Arc<FixtureCustody>,
    ring: Arc<KeyRing>,
    catalog: Arc<NamespaceCatalog>,
    active: SpacePlacement,
    next_commit: Cell<u64>,
    seeded_through: Lsn,
    share: CueShare,
    rows: u64,
    cue_rows: u64,
    text_bytes: u64,
    _root: TempDir,
}

impl SeededSpace {
    /// Publishes a generation and seeds `rows` rows, the cue term in the
    /// `share` of them, with one vector frame per row when `with_frames`.
    /// Panics naming the budget when the corpus would exceed a seeding limit.
    pub fn build(rows: u64, with_frames: bool, share: CueShare) -> Self {
        let corpus = if with_frames {
            Corpus::Hybrid
        } else {
            Corpus::Lexical
        };
        Self::build_inner(rows, corpus, share)
    }

    pub fn build_structured(rows: u64) -> Self {
        Self::build_inner(rows, Corpus::Structured, CueShare::Sparse)
    }

    fn build_inner(rows: u64, corpus: Corpus, share: CueShare) -> Self {
        let root = tempfile::tempdir().unwrap();
        let namespace = NamespaceId(NAMESPACE);
        let catalog =
            NamespaceCatalog::reconcile(root.path(), &[(namespace.raw(), "bench".into())]).unwrap();
        let locator = catalog.lookup(namespace).unwrap();
        std::fs::create_dir_all(locator.root()).unwrap();
        let control = MetadataDb::open(locator.metadata_db()).unwrap();
        let limit = NonZeroU64::MIN;
        let cache = NonZeroUsize::new(CACHE_BYTES).unwrap();
        SpacePlacements::new(control.db(), locator.uuid(), limit)
            .unwrap()
            .initialize()
            .unwrap();
        let ring = Arc::new(KeyRing::new(1, generate_kek().unwrap().as_ref()).unwrap());
        let signer = LogSigner::generate().unwrap();
        let mut custody = GenerationKeystore::create(
            &root.path().join("custody"),
            Arc::new(MemoryReplica::new()),
            signer.verifier(),
        )
        .unwrap();
        let mut continuation = SpacePublicationContinuation::new(
            &control,
            &catalog,
            namespace,
            &mut custody,
            &ring,
            cache,
            limit,
        )
        .unwrap();
        let registration = StagedSpaceRegistration::new(
            locator.uuid(),
            SpaceId::from([7; 16]),
            [4; 16],
            19,
            "bench".into(),
            None,
        )
        .unwrap();
        let SpaceProvisionOutcome::Published(receipt) =
            continuation.provision_first(registration).unwrap()
        else {
            panic!("bench fixture must publish its generation");
        };
        let active = continuation
            .active_after_publication(receipt)
            .unwrap()
            .placement();
        let identity = active.intent().identity();
        let paths = SpaceGenerationPaths::new(root.path(), &locator, identity).unwrap();
        let mut root_keys = GenerationRootKeys::new(identity, &mut custody, &ring).unwrap();
        let GenerationKeyState::Live(snapshot) = root_keys.lookup_existing().unwrap() else {
            panic!("bench generation must have a live key");
        };
        let binding = snapshot.binding();
        root_keys.admit_payload_key(binding, None).unwrap();
        if matches!(corpus, Corpus::Structured) {
            root_keys
                .admit_payload_key(binding, Some(WITNESS_SUBJECT))
                .unwrap();
        }
        let pin = PublishedSpaceRecords::pin(&paths, active, snapshot).unwrap();
        let custody = Arc::new(FixtureCustody(RwLock::new(custody)));
        let read_keys = Arc::new(
            GenerationReadKeys::open(
                pin.identity(),
                binding,
                ring.clone(),
                custody.clone(),
                NonZeroUsize::new(2).unwrap(),
            )
            .unwrap(),
        );
        let (db, pin) = pin.open_clean_pinned(cache).unwrap();
        let (cue_rows, text_bytes, seeded_through) = seed(
            &db,
            &pin,
            &catalog,
            active,
            &read_keys,
            Seeding {
                rows,
                corpus,
                share,
            },
        );
        if matches!(corpus, Corpus::Structured) {
            seed_fact(&db, RowScope::new(namespace, identity.space()), &read_keys);
        }
        drop(db);
        let resident = ResidentSpaceRecords::open(pin, namespace, &catalog, cache).unwrap();
        Self {
            resident,
            read_keys,
            custody,
            ring,
            catalog,
            active,
            next_commit: Cell::new(1),
            seeded_through,
            share,
            rows,
            cue_rows,
            text_bytes,
            _root: root,
        }
    }

    /// The generation's single writer, as a committing ENCODE holds it.
    pub fn write(&self) -> ResidentSpaceWrite {
        self.resident.try_write(self.identity()).unwrap()
    }

    /// One reader of the generation, as RECALL reads it.
    pub fn read(&self) -> ResidentSpaceRead {
        self.resident.try_read(self.identity()).unwrap()
    }

    pub fn catalog(&self) -> &Arc<NamespaceCatalog> {
        &self.catalog
    }

    pub fn namespace(&self) -> NamespaceId {
        NamespaceId(NAMESPACE)
    }

    pub fn read_keys(&self) -> &Arc<GenerationReadKeys> {
        &self.read_keys
    }

    pub fn payload_key_loader(
        &self,
    ) -> impl FnMut(Option<SubjectId>) -> Result<GenerationPayloadKey, GenerationKeyError> + Send + 'static
    {
        let identity = self.identity();
        let binding = self.read_keys.binding();
        let custody = self.custody.clone();
        let ring = self.ring.clone();
        move |subject| {
            let mut custody = custody.0.write().unwrap();
            GenerationRootKeys::new(identity, &mut custody, &ring)?
                .replay_payload_key(binding, subject)
        }
    }

    /// Commits one new ENCODE through the production commit path, so the
    /// space has taken a write since the last RECALL. Each call uses a fresh
    /// LSN, request and memory slot, under the caller's held `operation`.
    pub fn commit_encode(&self, operation: &ResidentSpaceWrite) {
        let step = self.next_commit.get();
        self.next_commit.set(step + 1);
        let slot = self.rows + step;
        let keys = self.read_keys.payload_key(None).unwrap();
        let payload = encode_payload(
            self.identity(),
            &self.catalog,
            keys.as_ref(),
            slot,
            row_text(slot, self.share),
            None,
            true,
        );
        operation
            .resident()
            .commit_encode(
                self.active,
                Lsn(self.seeded_through.raw() + step),
                &payload,
                keys.as_ref(),
            )
            .unwrap();
    }

    pub fn identity(&self) -> SpaceIdentity {
        self.read_keys.identity()
    }

    pub fn rows(&self) -> u64 {
        self.rows
    }

    pub fn share(&self) -> CueShare {
        self.share
    }

    pub fn cue_rows(&self) -> u64 {
        self.cue_rows
    }

    pub fn text_bytes(&self) -> u64 {
        self.text_bytes
    }
}

/// The ENCODE record of one row, as the write owner logs it.
fn encode_payload(
    identity: SpaceIdentity,
    catalog: &NamespaceCatalog,
    keys: &dyn SubjectDataKeys,
    slot: u64,
    text: String,
    subject: Option<MemorySubject>,
    vector: bool,
) -> SpaceEncodePayload {
    let id = memory_id(slot);
    let request = RequestId::from(u128::from(slot).to_be_bytes());
    let write = Write::single(
        WriteId::from_request(request, identity.space()),
        identity.space(),
        Phase::UpsertMemory {
            source_context: None,
            id,
            text,
            vector: vector.then(|| Box::new(unit_vector())),
            kind: MemoryKind::Episodic,
            salience: Salience::default(),
            session_id: SessionId::NONE,
            subject,
            tier: TrustTier::Observed,
            ingested_at: ingested_at(slot),
            arena_slot: id.slot(),
            embedding_model_fp: [20; 16],
            content_hash: None,
            deduplicate: false,
        },
    )
    .with_namespace(NamespaceId(NAMESPACE))
    .with_request_hash([6; 32]);
    let intent = SpaceEncodeIntent::new(identity, catalog, request, write).unwrap();
    brain_ops::writer::wal_map::space_encode_to_wal_payload(&intent, keys).unwrap()
}

/// Seeds every row through the production transaction commit, one
/// transaction per batch, and returns `(rows containing the cue, total text
/// bytes, the last seeding LSN)`.
fn seed(
    db: &MetadataDb,
    pin: &PublishedSpaceRecords,
    catalog: &NamespaceCatalog,
    active: SpacePlacement,
    keys: &GenerationReadKeys,
    Seeding {
        rows,
        corpus,
        share,
    }: Seeding,
) -> (u64, u64, Lsn) {
    let identity = pin.identity();
    let analyzer = ProcessLexicalAnalyzer;
    let lexical = LexicalIndexing::new(&analyzer, keys);
    let cue_term = lexical_terms(CUE).remove(0);
    let (mut cue_rows, mut text_bytes) = (0, 0);

    // A transaction seals its members under one payload key, so a row filed
    // under a subject commits alone. A hybrid corpus's rows then take their
    // vectors as the embedding worker settles them: one record per
    // `MAX_MEMORY_VECTORS_PER_RECORD` rows, appended through one frame sink.
    let frames = matches!(corpus, Corpus::Hybrid)
        .then(|| MemoryFrameSink::new(pin.generation().frame_paths().unwrap(), identity.space()));
    let mut lsn = Lsn::ZERO;
    let mut commit = |operations: Vec<SpaceEncodePayload>, slots: &[u64]| {
        lsn = lsn.next();
        let transaction = SpaceTransactionPayload::new(identity, TxnId::new(), operations).unwrap();
        pin.commit_space_transaction_indexed(
            db,
            NamespaceId(NAMESPACE),
            active,
            lsn,
            &transaction,
            keys,
            Some(&lexical),
        )
        .unwrap();
        if let Some(frames) = &frames {
            for chunk in slots.chunks(MAX_MEMORY_VECTORS_PER_RECORD) {
                lsn = lsn.next();
                settle_vectors(db, keys, frames, (identity, lsn), chunk);
            }
        }
    };
    let mut operations = Vec::new();
    let mut slots = Vec::new();
    for slot in 1..=rows {
        let (text, subject) = if matches!(corpus, Corpus::Structured) && slot == WITNESS_SLOT {
            (
                format!("{SUBJECT_NAME} practices {INTEREST}."),
                Some(MemorySubject::new(WITNESS_SUBJECT).unwrap()),
            )
        } else {
            (row_text(slot, share), None)
        };
        let terms: BTreeSet<String> = lexical_terms(&text).into_iter().collect();
        assert!(
            terms.len() <= MAX_TERMS_PER_ROW,
            "budget REBUILD_INSERTS: row {slot} has {} distinct lexical terms, limit {MAX_TERMS_PER_ROW}",
            terms.len(),
        );
        cue_rows += u64::from(terms.contains(&cue_term));
        text_bytes += text.len() as u64;
        let alone = subject.is_some();
        let operation = encode_payload(identity, catalog, keys, slot, text, subject, false);
        if alone {
            commit(vec![operation], &[slot]);
            continue;
        }
        operations.push(operation);
        slots.push(slot);
        if operations.len() as u64 == BATCH_ROWS {
            commit(std::mem::take(&mut operations), &slots);
            slots.clear();
        }
    }
    if !operations.is_empty() {
        commit(operations, &slots);
    }
    drop(commit);

    assert!(cue_rows > 0, "fixture: no row carries the cue term");
    assert!(
        text_bytes <= MAX_TEXT_BYTES,
        "budget REBUILD_BYTES: {text_bytes} text bytes, limit {MAX_TEXT_BYTES}",
    );
    (cue_rows, text_bytes, lsn)
}

/// Stores the unit vector of every row at `slots` as one settled embedding
/// record at `lsn`, as the embedding worker commits it.
fn settle_vectors(
    db: &MetadataDb,
    keys: &GenerationReadKeys,
    frames: &MemoryFrameSink,
    (identity, lsn): (SpaceIdentity, Lsn),
    slots: &[u64],
) {
    let memories: Vec<MemoryId> = slots.iter().map(|&slot| memory_id(slot)).collect();
    let entries = memories
        .iter()
        .map(|&memory| {
            MemoryVectorEntry::new(memory, None, [20; 16], Box::new(unit_vector())).unwrap()
        })
        .collect();
    let derived_at = ingested_at(slots[slots.len() - 1]);
    let record = SpaceMemoryVectors::new(
        identity,
        NamespaceId(NAMESPACE),
        SpaceMemoryVectors::batch_id(identity, derived_at, &memories),
        derived_at,
        entries,
    )
    .unwrap();
    let sealed = record.seal(keys).unwrap();
    let applied = commit_space_memory_vectors(
        db.statement_write_txn().unwrap(),
        &sealed,
        keys,
        frames,
        lsn,
    )
    .unwrap();
    assert!(
        applied
            .settlements()
            .iter()
            .all(|(_, settlement)| *settlement == MemoryVectorSettlement::Stored),
        "fixture: every seeded row stores its vector"
    );
}

/// Files the witness's entity and its `interest` fact, published as one graph
/// member after the seeded rows: reads see only published graph versions.
fn seed_fact(db: &MetadataDb, scope: RowScope, keys: &GenerationReadKeys) {
    let recorded_at = ingested_at(WITNESS_SLOT);
    let txn = db.statement_write_txn().unwrap();
    txn.begin_fixture_graph(scope);
    let person = brain_metadata::tables::entity_type::intern_open_class_type(
        &txn,
        scope,
        &brain_metadata::tables::entity_type::OpenClassName::parse("person").unwrap(),
        recorded_at,
    )
    .unwrap();
    let source = memory_id(WITNESS_SLOT);
    let entity = EntityId::new();
    let session = SessionId::NONE;
    entity_put(
        &txn,
        keys,
        scope,
        entity,
        person,
        &MentionWrite::named(WITNESS_SUBJECT, session, source, recorded_at, SUBJECT_NAME),
    )
    .unwrap();
    let predicate = predicate_intern(
        &txn,
        DeclScope::space("facts", scope.space_id_bytes),
        "interest",
        None,
        ObjectConstraint::ANY,
        1,
        "",
        false,
        recorded_at,
    )
    .unwrap();
    let extractor = ExtractorId::from(1);
    let fact = Statement::new_root(
        StatementId::new(),
        StatementKind::Fact,
        SubjectRef::Entity(entity),
        predicate,
        StatementObject::Value(StatementValue::Text(INTEREST.into())),
        Polarity::Affirmed,
        TrustTier::Asserted,
        WriterChannel::first_party(1),
        0.99,
        EvidenceRef::inline_from_slice(&[EvidenceEntry::from_parts(
            source,
            SourceGroup::from_group_id(1),
            0.99,
            recorded_at,
            extractor,
        )]),
        extractor,
        recorded_at,
        1,
    );
    txn.create_authored_fact(scope, session, &fact, keys, recorded_at)
        .unwrap();
    txn.commit_fixture_graph(scope, recorded_at, keys);
}
