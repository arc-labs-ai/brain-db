//! A published exact-space generation seeded with deterministic text rows.

use std::cell::Cell;
use std::collections::BTreeSet;
use std::num::{NonZeroU64, NonZeroUsize};
use std::sync::Arc;

use brain_core::{
    MemoryId, MemoryKind, NamespaceId, RequestId, Salience, SessionId, SpaceId, TrustTier,
    VECTOR_DIM,
};
use brain_crypto::{generate_kek, GenerationKeystore, KeyRing, LogSigner, MemoryReplica};
use brain_index::lexical_terms;
use brain_metadata::memory_frames::append_memory_frame_at;
use brain_metadata::tables::memory::{MemoryMetadata, MEMORIES_TABLE};
use brain_metadata::tables::memory_payload::{put_text_keyed, MemoryKeying};
use brain_metadata::{
    ensure_lexical_key, insert_terms, GenerationKeyState, GenerationRootKeys, InMemoryEntityKeys,
    LexicalAnalyzer, MetadataDb, PublishedSpaceRecords, RowScope, SpacePlacement, SpacePlacements,
    SpaceProvisionOutcome, SpacePublicationContinuation, StagedSpaceRegistration,
};
use brain_ops::write::{Phase, SpaceEncodeIntent, Write, WriteId};
use brain_planner::executor::{
    ProcessLexicalAnalyzer, ResidentSpaceRead, ResidentSpaceRecords, ResidentSpaceWrite,
};
use brain_storage::wal::Lsn;
use brain_storage::{NamespaceCatalog, SpaceGenerationPaths, SpaceIdentity};
use tempfile::TempDir;

pub const NAMESPACE: u32 = 7;
/// The term every RECALL cue searches for.
pub const CUE: &str = "needle";
/// Rows per seeding transaction.
pub const BATCH_ROWS: u64 = 1_024;
/// A row carries at most this many distinct lexical terms.
pub const MAX_TERMS_PER_ROW: usize = 8;
/// The cue term appears in at most this share of rows, in percent.
pub const MAX_CUE_PERCENT: u64 = 5;
/// Seeded text never exceeds this many bytes in total.
pub const MAX_TEXT_BYTES: u64 = 64 * 1024 * 1024;

const CACHE_BYTES: usize = 1024 * 1024;
const VOCABULARY: u64 = 17_576;
const FILLER_WORDS: u64 = 5;
const CUE_EVERY: u64 = 25;
const MARKER: u8 = 20;

/// Fixed key material every seeded payload and RECALL decrypts with.
pub fn recall_keys(
    _: Option<brain_core::SubjectId>,
) -> Result<InMemoryEntityKeys, brain_metadata::GenerationKeyError> {
    Ok(InMemoryEntityKeys::new([8; 32]))
}

pub fn unit_vector() -> [f32; VECTOR_DIM] {
    let mut vector = [0.0; VECTOR_DIM];
    vector[0] = 1.0;
    vector
}

fn memory_id(slot: u64) -> MemoryId {
    MemoryId::pack(NAMESPACE, slot, 1)
}

fn has_cue(slot: u64) -> bool {
    slot == 1 || slot.is_multiple_of(CUE_EVERY)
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

/// Deterministic text for one row: the cue on every 25th row, filler words elsewhere.
pub fn row_text(slot: u64) -> String {
    let mut words = Vec::new();
    if has_cue(slot) {
        words.push(CUE.to_owned());
    }
    words.extend((0..FILLER_WORDS).map(|position| filler_word(slot, position)));
    words.join(" ")
}

/// A generation holding `rows` memories, opened as a resident ready for RECALL.
pub struct SeededSpace {
    _root: TempDir,
    resident: ResidentSpaceRecords,
    identity: SpaceIdentity,
    catalog: Arc<NamespaceCatalog>,
    active: SpacePlacement,
    next_commit: Cell<u64>,
    rows: u64,
    cue_rows: u64,
    text_bytes: u64,
}

impl SeededSpace {
    /// Publishes a generation and seeds `rows` rows, with one vector frame per
    /// row when `with_frames`. Panics naming the budget when the corpus
    /// would exceed a lexical-lane limit.
    pub fn build(rows: u64, with_frames: bool) -> Self {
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
        let ring = KeyRing::new(1, generate_kek().unwrap().as_ref()).unwrap();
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
        let mut pin = || {
            let GenerationKeyState::Live(snapshot) =
                GenerationRootKeys::new(identity, &mut custody, &ring)
                    .unwrap()
                    .lookup_existing()
                    .unwrap()
            else {
                panic!("bench generation must have a live key");
            };
            PublishedSpaceRecords::pin(&paths, active, snapshot).unwrap()
        };

        let (cue_rows, text_bytes) = seed(pin(), rows, with_frames, cache);
        let resident = ResidentSpaceRecords::open(pin(), namespace, &catalog, cache).unwrap();
        Self {
            _root: root,
            resident,
            identity,
            catalog,
            active,
            next_commit: Cell::new(1),
            rows,
            cue_rows,
            text_bytes,
        }
    }

    /// The generation's single writer, as a committing ENCODE holds it.
    pub fn write(&self) -> ResidentSpaceWrite {
        self.resident.try_write(self.identity).unwrap()
    }

    /// One reader of the generation, as RECALL reads it.
    pub fn read(&self) -> ResidentSpaceRead {
        self.resident.try_read(self.identity).unwrap()
    }

    /// Commits one new ENCODE through the production commit path, so the
    /// space has taken a write since the last RECALL. Each call uses a fresh
    /// LSN, request and memory slot, under the caller's held `operation`.
    pub fn commit_encode(&self, operation: &ResidentSpaceWrite) {
        let step = self.next_commit.get();
        self.next_commit.set(step + 1);
        let slot = self.rows + step;
        let id = memory_id(slot);
        let space = self.identity.space();
        let request = RequestId::from(u128::from(step).to_be_bytes());
        let keys = recall_keys(None).unwrap();
        let write = Write::single(
            WriteId::from_request(request, space),
            space,
            Phase::UpsertMemory {
                id,
                text: row_text(slot),
                vector: Box::new(unit_vector()),
                kind: MemoryKind::Episodic,
                salience: Salience::default(),
                session_id: SessionId::DEFAULT,
                subject: None,
                tier: TrustTier::Observed,
                created_at_unix_nanos: 11 + step,
                occurred_at_unix_nanos: None,
                arena_slot: id.slot(),
                embedding_model_fp: [20; 16],
                content_hash: None,
                deduplicate: false,
            },
        )
        .with_namespace(NamespaceId(NAMESPACE))
        .with_request_hash([6; 32]);
        let intent = SpaceEncodeIntent::new(self.identity, &self.catalog, request, write).unwrap();
        let payload =
            brain_ops::writer::wal_map::space_encode_to_wal_payload(&intent, &keys).unwrap();
        operation
            .resident()
            .commit_encode(self.active, Lsn(step), &payload, &keys)
            .unwrap();
    }

    pub fn identity(&self) -> SpaceIdentity {
        self.identity
    }

    pub fn rows(&self) -> u64 {
        self.rows
    }

    pub fn cue_rows(&self) -> u64 {
        self.cue_rows
    }

    pub fn text_bytes(&self) -> u64 {
        self.text_bytes
    }
}

/// Seeds every row, closes the writer database, and returns
/// `(rows containing the cue, total text bytes)`.
fn seed(
    pin: PublishedSpaceRecords,
    rows: u64,
    with_frames: bool,
    cache: NonZeroUsize,
) -> (u64, u64) {
    let (db, pin) = pin.open_clean_pinned(cache).unwrap();
    let identity = pin.generation().identity();
    let scope = RowScope::new(NamespaceId(NAMESPACE), identity.space());
    let keys = recall_keys(None).unwrap();
    let frame_paths = with_frames.then(|| pin.generation().frame_paths().unwrap());
    let vector = unit_vector();
    let cue_term = lexical_terms(CUE).remove(0);
    let stamp = ProcessLexicalAnalyzer.stamp();
    let (mut cue_rows, mut text_bytes) = (0, 0);

    let mut next = 1;
    while next <= rows {
        let end = (next + BATCH_ROWS - 1).min(rows);
        let txn = db.write_txn().unwrap();
        {
            for slot in next..=end {
                let id = memory_id(slot);
                let text = row_text(slot);
                let terms: BTreeSet<String> = lexical_terms(&text).into_iter().collect();
                assert!(
                    terms.len() <= MAX_TERMS_PER_ROW,
                    "budget REBUILD_INSERTS: row {slot} has {} distinct lexical terms, limit {MAX_TERMS_PER_ROW}",
                    terms.len(),
                );
                cue_rows += u64::from(terms.contains(&cue_term));
                text_bytes += text.len() as u64;
                let mut row = MemoryMetadata::new_active(
                    id,
                    NamespaceId(NAMESPACE),
                    identity.space(),
                    SessionId::DEFAULT,
                    id.slot(),
                    id.version(),
                    None,
                    TrustTier::Observed,
                    MemoryKind::Episodic,
                    [MARKER; 16],
                    0.5,
                    u32::from(MARKER),
                    1000 + u64::from(MARKER),
                );
                row.text_size = u32::try_from(text.len()).unwrap();
                txn.open_table(MEMORIES_TABLE)
                    .unwrap()
                    .insert(id.to_be_bytes(), &row)
                    .unwrap();
                let keying = MemoryKeying::of_row(scope, &row).unwrap();
                put_text_keyed(&txn, Some(&keys), &keying, id, text.as_bytes()).unwrap();
                let term_key =
                    ensure_lexical_key(&txn, Some(&keys), NAMESPACE, identity.space(), &stamp)
                        .unwrap();
                let digests: Vec<_> = terms.iter().map(|term| term_key.digest(term)).collect();
                insert_terms(&txn, id, &digests).unwrap();
                if let Some(paths) = &frame_paths {
                    append_memory_frame_at(&txn, paths, scope, &keys, id, &vector).unwrap();
                }
            }
        }
        txn.commit().unwrap();
        next = end + 1;
    }
    drop(db);
    drop(pin);

    assert!(cue_rows > 0, "fixture: no row carries the cue term");
    assert!(
        cue_rows * 100 <= rows * MAX_CUE_PERCENT,
        "budget LEXICAL_CANDIDATES: cue term in {cue_rows} of {rows} rows, limit {MAX_CUE_PERCENT}%",
    );
    assert!(
        text_bytes <= MAX_TEXT_BYTES,
        "budget REBUILD_BYTES: {text_bytes} text bytes, limit {MAX_TEXT_BYTES}",
    );
    (cue_rows, text_bytes)
}
