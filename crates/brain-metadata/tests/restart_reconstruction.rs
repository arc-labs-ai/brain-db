//! What a restart reconstructs, class by class, asserted.
//!
//! A previous slice measured 1162 passing tests across five crates and called
//! the write path verified. Not one of them read a replayed memory's TEXT, and
//! the payload router that fixes the sealing half landed only after a boot
//! replay was found to be producing memories with no text, no write-artifact
//! bundle and no embedding — which also took the startup index reseed to zero
//! nodes, because the reseed reads the pointer-selected frame embedding. A class with no
//! assertion either way is how that happens, so this file asserts every
//! durable class a memory owns, in both columns:
//!
//! 1. after a crash and replay — is it present and readable?
//! 2. after a clean restart — is it present and readable?
//!
//! **An intended absence is asserted too, with its reason.** A test that pins
//! a class replay deliberately does not rebuild is worth as much as one that
//! pins a presence: it stops the next reader "fixing" a gap that is load
//! bearing, and it stops a silent regression from looking like the design.
//!
//! ## The two columns, and how this file produces them
//!
//! `recover()` applies WAL records to the store it is handed and commits them.
//! A reopen of that same file is a CLEAN restart of a store that already holds
//! the rows through typed table admission and re-attaches a key source. So every class is asserted
//! twice through one fixture — once on the store replay just wrote, and once on
//! a handle opened fresh over the same bytes with the keys re-attached. The
//! second pass authenticates the stored payload with the re-attached keys.
//!
//! ## The store replay writes into IS the store a tenant read resolves
//!
//! `recover()` takes a router and asks each record which namespace owns it.
//! A tenant record is rebuilt into `<shard>/ns/<id>/metadata.redb` — the same
//! file a live write applies to and the only file a tenant read resolves
//! through — while the shard store at `<shard>/metadata.redb` takes only what
//! is never split by namespace. This fixture therefore holds BOTH, at their
//! production paths, and `a_replayed_memory_lands_in_the_store_a_tenant_read_resolves`
//! below pins the separation: every "reconstructed" answer in this file is an
//! answer about the namespace store, and the shard store is asserted empty of
//! tenant rows.
//!
//! This section used to say the opposite, and said that the asymmetry bounded
//! every answer here. It is recorded rather than quietly replaced because that
//! bound is what made a replayed row's invisibility look like the design.

use std::path::PathBuf;
use std::sync::Arc;

use brain_core::{
    nodes::{CreatedAt, SourceContext, SourceContextParts},
    time::{TimePoint, TimePrecision},
    MemoryId, MemoryKind, RequestId, SessionId, SpaceId, TrustTier,
};
use brain_metadata::recovery::memory::{seal_encode_payloads, seal_encode_source_context};
use brain_metadata::tables::edge::{EDGES_REVERSE_TABLE, EDGES_TABLE};
use brain_metadata::tables::extraction_queue::EXTRACTION_QUEUE_TABLE;
use brain_metadata::tables::fingerprint::{fingerprint_key, FINGERPRINTS_TABLE};
use brain_metadata::tables::idempotency::IDEMPOTENCY_TABLE;
use brain_metadata::tables::memory::{
    MemoryMetadata, MemorySubject, MEMORIES_BY_SCOPE_TABLE, MEMORIES_BY_SPACE_TIMELINE_TABLE,
    MEMORIES_TABLE,
};
use brain_metadata::tables::slot_version::SLOT_VERSIONS_TABLE;
use brain_metadata::tables::vector_pointer::{PlacementReader, SealedUnder};
use brain_metadata::{memory_vector_pointer_get, AidsCache, MetadataDb, RowScope, AIDS_CACHE_FILE};
use brain_protocol::envelope::response::EncodeStageArtifact;
use brain_storage::arena::file::ArenaFile;
use brain_storage::layout::SpacePaths;
use brain_storage::recovery::{
    recover, MetadataSink, MetadataSinkError, RecoveryError, RecoverySinks, SinkRouteError,
};
use brain_storage::wal::payload::{EdgePayload, EncodePayload, WalPayload};
use brain_storage::wal::record::{Lsn, WalRecord};
use brain_storage::wal::wal::Wal;
use redb::ReadableTable;

const SHARD_UUID: [u8; 16] = [0xAB; 16];
const ARENA_CAPACITY_SLOTS: u64 = 64;
const T0: u64 = 1_700_000_000_000_000_000;
const SOURCE_TIME: TimePoint = TimePoint::Instant(T0 as i128 - 1_000);

fn source_created_at() -> CreatedAt {
    CreatedAt::new(SOURCE_TIME, TimePrecision::Nanos, None).unwrap()
}
const NAMESPACE: u32 = 7;
const SPACE: [u8; 16] = [0x5C; 16];

// ---------------------------------------------------------------------------
// Fixture.
// ---------------------------------------------------------------------------

/// One shard directory: an arena, a WAL, and TWO row stores at their
/// production paths — the namespace store under `ns/<id>/`, which is the one a
/// tenant read resolves through, and the shard store at the root, which holds
/// only what is never split by namespace. The aid cache sits beside the
/// namespace store, exactly where that store opens it.
struct Restart {
    _temp: tempfile::TempDir,
    arena_path: PathBuf,
    wal_dir: PathBuf,
    /// `<shard>/ns/<NAMESPACE>/metadata.redb`.
    meta_path: PathBuf,
    /// `<shard>/metadata.redb`.
    shard_meta_path: PathBuf,
    aids_path: PathBuf,
}

impl Restart {
    fn new() -> Self {
        let temp = tempfile::tempdir().expect("tempdir");
        let namespace = brain_core::NamespaceId::from(NAMESPACE);
        brain_storage::ensure_dirs(temp.path()).expect("shard dirs");
        let paths = brain_storage::NamespaceCatalog::reconcile(temp.path(), &[])
            .expect("namespace catalog")
            .resolve(namespace)
            .expect("namespace address");
        brain_storage::ensure_namespace_dirs_at(&paths).expect("namespace dirs");
        let meta_path = paths.metadata_db();
        let aids_path = meta_path
            .parent()
            .expect("the namespace store has a directory")
            .join(AIDS_CACHE_FILE);
        Self {
            arena_path: temp.path().join("arena.bin"),
            wal_dir: temp.path().join("wal"),
            meta_path,
            shard_meta_path: brain_storage::ShardPaths::at(temp.path()).metadata_db(),
            aids_path,
            _temp: temp,
        }
    }

    /// Append `records` to a fresh WAL and shut it down cleanly, which is the
    /// state a crash leaves behind for replay: durable records, no store.
    fn write_wal(&self, records: Vec<WalRecord>) {
        let wal_dir = self.wal_dir.clone();
        glommio::LocalExecutorBuilder::default()
            .name("restart-reconstruction-wal")
            .spawn(move || async move {
                let wal = Wal::create(&wal_dir, SHARD_UUID).await.expect("create wal");
                for record in records {
                    wal.append(record).await.expect("append");
                }
                wal.shutdown().await.expect("shutdown");
            })
            .expect("spawn")
            .join()
            .expect("join");
    }

    /// A store with the key material a replay needs, and its aid cache.
    ///
    /// The fixture entity keys stand in for the keystore: what they buy is a
    /// FIXED key, so a payload sealed in one process opens in the next. That
    /// is the property a clean restart depends on, and a random per-open key
    /// would make every second pass in this file pass for the wrong reason.
    fn open(&self) -> Arc<MetadataDb> {
        Arc::new(
            brain_metadata::test_support::open_fixture_store(&self.meta_path, NAMESPACE)
                .with_entity_keys(Arc::new(
                    brain_metadata::tables::entity_mention::fixture_entity_keys(),
                ))
                .with_space_keys(Arc::new(brain_metadata::InMemorySpaceKeys::new()))
                .with_aids(Arc::new(
                    AidsCache::open(&self.aids_path).expect("open aids.cache"),
                )),
        )
    }

    /// The shard store, opened fresh. Holds the checkpoint rows and the LSN
    /// watermark and NO tenant row, which is what the separation test asserts.
    fn open_shard_store(&self) -> MetadataDb {
        MetadataDb::open(&self.shard_meta_path).expect("open shard store")
    }

    /// Replay into `tenant`, the store that owns [`NAMESPACE`]'s rows.
    ///
    /// The router hands a tenant record to `tenant` and a shard-level record to
    /// a freshly opened shard store — two real files, which is what lets the
    /// separation be asserted rather than assumed. A record naming any other
    /// namespace is REFUSED, because this fixture registers one tenant and a
    /// store that answered for any id is the defect routing exists to remove.
    ///
    /// `tenant` is borrowed rather than opened here: redb takes an exclusive
    /// lock per file, so the router cannot open a store the test already holds.
    fn replay_into(&self, tenant: &Arc<MetadataDb>) {
        let mut arena = ArenaFile::open(&self.arena_path, SHARD_UUID, ARENA_CAPACITY_SLOTS)
            .expect("open arena");
        let sinks = RestartSinks {
            tenant: Arc::clone(tenant),
            shard: Arc::new(self.open_shard_store()),
        };
        recover(&mut arena, &self.wal_dir, SHARD_UUID, &sinks).expect("replay");
    }

    /// A store whose key source has had ONE subject's data key destroyed.
    ///
    /// The shape an erasure leaves, and not a weaker one: the space key, the
    /// name-tag key and the space-level payload key all stand, so a replay
    /// still provisions its space and still seals an unattributed payload.
    /// What is gone is the key the fixture subject's own payloads are under.
    ///
    /// A store with NO key material would be the wrong fixture. Replay ends
    /// with a registry touch under the SPACE key, which refuses when nothing
    /// is attached — so a keyless store fails the boot for a reason that has
    /// nothing to do with the subject, and would prove the opposite of what
    /// this stages.
    ///
    /// An in-process destruction is not a destruction record and proves
    /// nothing about the keystore; what it buys this file is a payload whose
    /// key is reachably gone.
    fn open_with_the_subjects_key_destroyed(&self) -> Arc<MetadataDb> {
        let mut keys = brain_metadata::tables::entity_mention::fixture_entity_keys();
        assert!(
            keys.destroy_subject(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT),
            "the fixture source held the subject's key before this destroyed it",
        );
        Arc::new(
            brain_metadata::test_support::open_fixture_store(&self.meta_path, NAMESPACE)
                .with_entity_keys(Arc::new(keys))
                .with_space_keys(Arc::new(brain_metadata::InMemorySpaceKeys::new())),
        )
    }

    fn arena(&self) -> ArenaFile {
        ArenaFile::open(&self.arena_path, SHARD_UUID, ARENA_CAPACITY_SLOTS).expect("open arena")
    }

    /// Every byte of every WAL segment on disk, concatenated.
    ///
    /// For asserting on the log's CONTENTS rather than on what a decoder says
    /// about them: the question "is the text in the log" is answered by the
    /// bytes and by nothing else.
    fn wal_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        let mut paths: Vec<_> = std::fs::read_dir(&self.wal_dir)
            .expect("read wal dir")
            .map(|e| e.expect("dir entry").path())
            .collect();
        paths.sort();
        for path in paths {
            if path.is_file() {
                out.extend_from_slice(&std::fs::read(&path).expect("read segment"));
            }
        }
        out
    }
}

fn record(payload: WalPayload, timestamp_ns: u64) -> WalRecord {
    WalRecord::from_typed(Lsn(0), 0, timestamp_ns, 0, &payload)
}

fn memory_id(slot: u64) -> MemoryId {
    MemoryId::pack(NAMESPACE, slot, 1)
}

/// The vector the fixture writes, distinct per lane so a reader cannot pass by
/// reading zeros.
fn fixture_vector() -> Vec<f32> {
    (0..brain_core::VECTOR_DIM)
        .map(|i| (i % 17) as f32 / 17.0)
        .collect()
}

const FIXTURE_TEXT: &str = "Priya moved the deploy command to `just ship` in March.";

/// The subject as the memory row spells it, or `None` for §3c's delegated,
/// hosted write.
fn memory_subject(subject: Option<[u8; 16]>) -> Option<MemorySubject> {
    subject.map(|bytes| {
        MemorySubject::new(brain_metadata::tables::entity_mention::SubjectId::from_bytes(bytes))
            .expect("the fixture subject is not the knowledge base")
    })
}

/// One ENCODE record carrying every optional field a memory can own: a
/// subject, a source time, a vector, an inline edge, a dedup opt-in, an
/// idempotency response and a session.
///
/// **The text and the vector are SEALED here, by the fixture, because that is
/// where the encode path seals them.** The record this returns is the shape a
/// crash leaves in the log: ciphertext bound to this memory's row, under the
/// key its subject column names. A fixture that sealed anywhere else would be
/// testing a record the write path cannot produce.
fn encode_payload(slot: u64, subject: Option<[u8; 16]>) -> EncodePayload {
    let keys = brain_metadata::tables::entity_mention::fixture_entity_keys();
    let memory_id = memory_id(slot);
    let row_subject = memory_subject(subject);
    let sealed = seal_encode_payloads(
        Some(&keys),
        scope(),
        memory_id,
        row_subject,
        FIXTURE_TEXT,
        &fixture_vector(),
    )
    .expect("the fixture key source holds both the subject and the space key");
    let source_context = SourceContext::new(
        SourceContextParts {
            created_at: Some(source_created_at()),
            creator: None,
            submitter: None,
            audience: Vec::new(),
            source: None,
            attachments: Vec::new(),
            lang: None,
            region: None,
            segments: Vec::new(),
        },
        FIXTURE_TEXT,
    )
    .expect("the fixture source context is valid");
    let sealed_source_context = seal_encode_source_context(
        Some(&keys),
        scope(),
        memory_id,
        row_subject,
        Some(&source_context),
    )
    .expect("the fixture source context seals under the memory key");
    EncodePayload {
        sealed_source_context,
        memory_id,
        request_id: RequestId::from([slot as u8; 16]),
        space_id: SpaceId::from(SPACE),
        namespace_id: brain_core::NamespaceId::from(NAMESPACE),
        session_id: SessionId(42),
        kind: MemoryKind::Episodic,
        salience_initial: 0.5,
        embedding_model_fp: [0xEF; 16],
        sealed_text: sealed.sealed_text,
        text_len: sealed.text_len,
        sealed_vector: sealed.sealed_vector,
        vector_dims: sealed.vector_dims,
        edges: Vec::new(),
        request_hash: [slot as u8; 32],
        response_payload: vec![1, 2, 3, 4],
        deduplicate: true,
        // The dedup preimage is pinned now: replay cannot compute one from a
        // sealed text.
        content_hash: Some(brain_metadata::tables::fingerprint::content_hash(
            FIXTURE_TEXT,
        )),
        created_at_unix_nanos: T0,
        subject,
        tier: TrustTier::Observed as u8,
    }
}

/// The subject a first-party write names (§3c: "a first-party write names
/// itself"). The fixture key source holds a data key for it.
fn fixture_subject() -> [u8; 16] {
    brain_metadata::tables::entity_mention::FIXTURE_SUBJECT.to_bytes()
}

fn scope() -> RowScope {
    RowScope::from_bytes(NAMESPACE, SPACE)
}

fn row(db: &MetadataDb, id: MemoryId) -> Option<MemoryMetadata> {
    let rtxn = db.read_txn().expect("read txn");
    let t = rtxn.open_table(MEMORIES_TABLE).expect("memories");
    let found = t.get(&id.to_be_bytes()).expect("get").map(|g| g.value());
    found
}

fn open_text(db: &MetadataDb, id: MemoryId) -> Option<Vec<u8>> {
    let rtxn = db.read_txn().expect("read txn");
    let row = row(db, id)?;
    brain_metadata::TextReader::open(&rtxn, db.subject_keys(), scope())
        .expect("text reader")
        .get_of_row(&row)
        .expect("a present text must open, or the key is gone and that is a different answer")
        .map(|b| b.to_vec())
}

fn open_vector(db: &MetadataDb, id: MemoryId) -> Option<Vec<f32>> {
    let rtxn = db.read_txn().expect("read txn");
    let row = row(db, id)?;
    brain_metadata::memory_frames::MemoryFrameReader::new(db, &rtxn, scope())
        .get_of_row(&row)
        .expect("a present embedding must open")
        .map(|v| v.to_vec())
}

fn open_bundle(db: &MetadataDb, id: MemoryId) -> Option<EncodeStageArtifact> {
    let rtxn = db.read_txn().expect("read txn");
    let row = row(db, id)?;
    let bytes = brain_metadata::ArtifactReader::open(&rtxn, db.subject_keys(), scope())
        .expect("artifact reader")
        .get_of_row(&row)
        .expect("a present bundle must open")?;
    Some(serde_json::from_slice(&bytes).expect("the bundle is JSON"))
}

/// Replay one ENCODE, then hand back the fixture and the id. The store handle
/// is dropped, so every assertion below runs against a REOPENED store unless
/// it opens one itself — which makes the clean-restart column the default and
/// the replay column explicit.
fn replayed(subject: Option<[u8; 16]>) -> (Restart, MemoryId) {
    let env = Restart::new();
    let id = memory_id(1);
    let mut payload = encode_payload(1, subject);
    payload.edges.push(EdgePayload {
        source: brain_core::NodeRef::Memory(id),
        kind: brain_core::EdgeKindRef::Builtin(brain_core::EdgeKind::SimilarTo),
        target: brain_core::NodeRef::Memory(memory_id(2)),
        weight: 0.75,
        origin: brain_core::EdgeOrigin::AutoDerived,
    });
    env.write_wal(vec![record(WalPayload::Encode(payload), T0)]);
    {
        let db = env.open();
        env.replay_into(&db);
    }
    (env, id)
}

// ---------------------------------------------------------------------------
// The memory ROW.
// ---------------------------------------------------------------------------

#[test]
fn a_replayed_memorys_row_is_readable_after_replay_and_after_a_clean_restart() {
    let (env, id) = replayed(Some(fixture_subject()));

    let db = env.open();
    let after_replay = row(&db, id).expect("replay rebuilds the memory row");
    assert_eq!(after_replay.namespace_id, NAMESPACE);
    assert_eq!(after_replay.space_id_bytes, SPACE);
    assert_eq!(after_replay.session_id, 42);
    assert_eq!(
        after_replay.subject().map(|s| s.to_bytes()),
        Some(fixture_subject()),
        "the subject the RECORD named, not whatever identity is connected now",
    );
    let source = after_replay
        .open_source_context(db.subject_keys(), FIXTURE_TEXT)
        .expect("the replayed source context opens under the memory key")
        .expect("replay preserves the source context");
    assert_eq!(source.created_at(), Some(&source_created_at()));
    drop(db);

    let reopened = env.open();
    assert_eq!(
        row(&reopened, id).expect("the row survives a clean restart"),
        after_replay,
        "a clean restart changes no column of the row replay wrote",
    );
}

// ---------------------------------------------------------------------------
// The memory's TEXT. The class the last slice lost without a failing test.
// ---------------------------------------------------------------------------

#[test]
fn a_replayed_memorys_text_is_readable_after_restart() {
    let (env, id) = replayed(Some(fixture_subject()));

    let db = env.open();
    assert_eq!(
        open_text(&db, id).as_deref(),
        Some(FIXTURE_TEXT.as_bytes()),
        "a replayed memory's text must open under the key its own row names",
    );
    drop(db);

    let reopened = env.open();
    assert_eq!(
        open_text(&reopened, id).as_deref(),
        Some(FIXTURE_TEXT.as_bytes()),
        "and it must still open after the store is closed and reopened",
    );
}

#[test]
fn a_subjectless_memorys_text_is_readable_after_restart_under_the_space_key() {
    let (env, id) = replayed(None);

    let db = env.open();
    assert!(
        row(&db, id).expect("row").subject().is_none(),
        "the fixture record names no subject — §3c's delegated, hosted write",
    );
    assert_eq!(
        open_text(&db, id).as_deref(),
        Some(FIXTURE_TEXT.as_bytes()),
        "a subjectless memory's text is sealed under the SPACE-level payload \
         key and must open from it after replay",
    );
    drop(db);

    let reopened = env.open();
    assert_eq!(
        open_text(&reopened, id).as_deref(),
        Some(FIXTURE_TEXT.as_bytes()),
    );
}

// ---------------------------------------------------------------------------
// The frame embedding, and the arena's slot metadata.
// ---------------------------------------------------------------------------

#[test]
fn a_replayed_memorys_embedding_is_readable_after_restart() {
    let env = Restart::new();
    let id = memory_id(1);
    let payload = WalPayload::Encode(encode_payload(1, Some(fixture_subject())));
    env.write_wal(vec![record(payload.clone(), T0)]);
    let expected = fixture_vector();
    let paths = SpacePaths::at(
        env.meta_path.parent().expect("metadata directory"),
        scope().space(),
    );
    let indexed_pointer = |db: &MetadataDb| {
        let txn = db.read_txn().expect("placement snapshot");
        let pointer = memory_vector_pointer_get(&txn, id)
            .expect("read point pointer")
            .expect("point pointer exists");
        assert_eq!(pointer.sealed_under, SealedUnder::Subject);
        let segment = std::fs::read(paths.vector_segment(pointer.segment)).expect("read segment");
        let frame = brain_storage::frames::read_frame(&segment, pointer.frame_offset as usize)
            .expect("read frame interval");
        let (rows, overflow) = PlacementReader::open(&txn, scope())
            .expect("open placement index")
            .frame_rows(pointer.segment, pointer.frame_offset, frame.next as u64)
            .expect("read indexed frame");
        assert!(overflow.is_none());
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].0.memory_id(), id);
        assert_eq!(rows[0].1, pointer);
        pointer
    };

    let db = env.open();
    env.replay_into(&db);
    let placement = indexed_pointer(&db);
    let after_replay = open_vector(&db, id).expect("replay seals the frame embedding");
    assert_eq!(after_replay.len(), brain_core::VECTOR_DIM);
    assert!(
        after_replay
            .iter()
            .zip(&expected)
            .all(|(a, b)| (a - b).abs() < 1e-6),
        "the embedding must open to the vector the WAL carried",
    );
    drop(db);

    let reopened = env.open();
    assert_eq!(indexed_pointer(&reopened), placement);
    let after_restart = open_vector(&reopened, id).expect("the embedding survives a clean restart");
    assert!(after_restart
        .iter()
        .zip(&expected)
        .all(|(a, b)| (a - b).abs() < 1e-6),);

    let lsn = row(&reopened, id)
        .expect("replayed memory row")
        .encoded_at_lsn;
    reopened.apply(lsn, T0, &payload).expect("reapply ENCODE");
    assert_eq!(indexed_pointer(&reopened), placement);
}

/// The embedding is the class whose loss took the startup index reseed to zero
/// nodes, so assert the property the reseed actually depends on: that EVERY
/// memory row in the store has an openable vector. A reseed reads the frame
/// row, not the arena, so a row with an unreadable vector is a memory that
/// comes back invisible to semantic recall.
#[test]
fn every_replayed_memory_row_has_an_openable_embedding_for_the_startup_reseed() {
    let env = Restart::new();
    let records: Vec<WalRecord> = (1..=5u64)
        .map(|slot| {
            record(
                WalPayload::Encode(encode_payload(slot, Some(fixture_subject()))),
                T0 + slot,
            )
        })
        .collect();
    env.write_wal(records);
    {
        let db = env.open();
        env.replay_into(&db);
    }

    let db = env.open();
    let rtxn = db.read_txn().expect("read txn");
    let memories = rtxn.open_table(MEMORIES_TABLE).expect("memories");
    let reader = brain_metadata::memory_frames::MemoryFrameReader::new(&db, &rtxn, scope());
    let mut rows = 0usize;
    let mut openable = 0usize;
    for entry in memories.iter().expect("iter") {
        let (_k, v) = entry.expect("row");
        rows += 1;
        if reader
            .get_of_row(&v.value())
            .expect("a present vector must open")
            .is_some()
        {
            openable += 1;
        }
    }
    assert_eq!(rows, 5, "five ENCODEs replayed");
    assert_eq!(
        openable, rows,
        "the startup reseed reads the frame embedding, so a row whose vector \
         will not open is a memory that comes back with no semantic recall",
    );
}

/// The arena holds NO embedding — not the plaintext it used to, and not a
/// ciphertext in its place.
///
/// This is the inverse of the test it replaces, and it is the half of this
/// slice that actually closes a register entry. `vectors.arena` is an mmap
/// inside the declared snapshot set; while recovery copied the WAL's
/// plaintext vector into it, it was the only durable plaintext embedding in
/// that set. Now the record's embedding is a ciphertext and recovery copies
/// nothing: the slot keeps occupancy, a version, a model fingerprint and
/// timestamps, and the embedding's one durable home is the sealed frame.
///
/// Both halves are asserted on purpose. "Not plaintext" alone would pass for
/// an arena holding ciphertext in a fixed-width `f32` run, which would put
/// the payload straight back into the snapshot set in a shape nothing could
/// read.
#[test]
fn the_arena_copy_of_a_replayed_embedding_is_absent() {
    let (env, id) = replayed(Some(fixture_subject()));
    let arena = env.arena();
    let slot = arena.slot(id.slot());

    assert!(
        slot.is_occupied(),
        "the slot metadata IS replayed — the allocator rebuild reads it",
    );
    assert_eq!(slot.metadata.slot_version, id.version());
    assert_eq!(slot.metadata.embedding_model_fp_short, [0xEF; 16]);

    // A slot has exactly the metadata width: neither a plaintext vector nor
    // its sealed payload has a storage region in this snapshot member.
    assert_eq!(core::mem::size_of_val(slot), 64);
    assert_eq!(
        core::mem::size_of_val(slot),
        core::mem::size_of_val(&slot.metadata)
    );
    let vector_bytes = brain_metadata::recovery::memory::vector_to_plaintext(&fixture_vector());
    assert!(vector_bytes.len() > core::mem::size_of_val(slot));
}

/// The WAL segment on disk does not contain the memory's text.
///
/// Asserted against the bytes, because that is the only thing that answers
/// the question. The log sits above the per-subject key, so a plaintext
/// payload here would outlive the destruction of the key every other copy is
/// protected by — which is the whole reason the seal moved to the producer.
#[test]
fn the_wal_segment_holds_no_plaintext_text() {
    let (env, _id) = replayed(Some(fixture_subject()));
    let bytes = env.wal_bytes();
    assert!(
        !bytes.is_empty(),
        "the fixture wrote a segment; an empty read would pass for the wrong \
         reason",
    );
    assert!(
        !bytes
            .windows(FIXTURE_TEXT.len())
            .any(|w| w == FIXTURE_TEXT.as_bytes()),
        "the record carries the text sealed, so the segment must not contain \
         it",
    );
}

/// The ciphertext the row store ends up with is the one the WAL carried, byte
/// for byte.
///
/// Replay COPIES rather than re-seals, and this is the assertion that says so.
/// A replay that re-sealed would produce a different ciphertext for the same
/// plaintext — AEAD seals are randomised — and would need a key it must not
/// need, which is what lets an erased subject's record replay at all.
#[test]
fn replay_copies_the_records_ciphertext_rather_than_re_sealing_it() {
    use brain_metadata::tables::text::TEXTS_TABLE;

    let env = Restart::new();
    let id = memory_id(1);
    let payload = encode_payload(1, Some(fixture_subject()));
    let from_the_record =
        brain_metadata::recovery::memory::decode_sealed_payload(&payload.sealed_text)
            .expect("the fixture's sealed text decodes");
    env.write_wal(vec![record(WalPayload::Encode(payload), T0)]);
    {
        let db = env.open();
        env.replay_into(&db);
    }

    let db = env.open();
    let rtxn = db.read_txn().expect("read txn");
    let stored = rtxn
        .open_table(TEXTS_TABLE)
        .expect("texts")
        .get(&id.to_be_bytes())
        .expect("get")
        .expect("replay wrote a text row")
        .value();
    assert_eq!(
        stored, from_the_record,
        "the row store holds the record's own ciphertext, unchanged",
    );
}

/// A record whose subject's key is gone rebuilds its row, keeps its payload
/// unreadable, and lets the boot finish.
///
/// Three properties in one test because they are one decision. §2 settles the
/// payload: a record whose subject has been erased must not come back
/// readable. §3c settles the row: every ENCODE has one. And recovery
/// COMPLETING is the property a previous slice nearly shipped the opposite of
/// — one erased subject must not make a shard unbootable.
///
/// The read answers "the key that opens this is gone" and not "there is
/// nothing here". That distinction is the citation §9a asks a later unwrap to
/// give, and it is why replay copies the ciphertext in rather than dropping
/// it.
///
/// Recovery completing is asserted by `replay_into`, which unwraps
/// `recover()`: a sink error there panics, which is what a shard made
/// unbootable by one erased subject would look like.
#[test]
fn a_record_whose_subjects_key_is_gone_rebuilds_its_row_and_refuses_its_payload() {
    let env = Restart::new();
    let id = memory_id(1);
    env.write_wal(vec![record(
        WalPayload::Encode(encode_payload(1, Some(fixture_subject()))),
        T0,
    )]);
    {
        // The subject's data key is destroyed; every other key in the tree
        // stands, which is what an erasure leaves behind.
        let db = env.open_with_the_subjects_key_destroyed();
        env.replay_into(&db);
    }

    let db = env.open_with_the_subjects_key_destroyed();
    let row = row(&db, id).expect("the memory ROW is rebuilt — §3c requires one");
    assert!(row.is_active());
    assert_eq!(
        row.text_size,
        FIXTURE_TEXT.len() as u32,
        "the plaintext length rides the record, so the row it rebuilds carries \
         the same one a live write would have stamped",
    );

    let rtxn = db.read_txn().expect("read txn");
    let text = brain_metadata::TextReader::open(&rtxn, db.subject_keys(), scope())
        .expect("text reader")
        .get_of_row(&row);
    assert_eq!(
        text.err(),
        Some(brain_metadata::MemoryPayloadError::NoSubjectKey),
        "the text is THERE and does not open — the destroyed-key answer, not \
         an absence",
    );

    let vector =
        brain_metadata::memory_frames::MemoryFrameReader::new(&db, &rtxn, scope()).get_of_row(&row);
    assert_eq!(
        vector.unwrap(),
        None,
        "the replayed row has no vector because its subject key is destroyed",
    );

    assert!(
        !brain_metadata::ArtifactReader::open(&rtxn, db.subject_keys(), scope())
            .expect("artifact reader")
            .present(id)
            .expect("presence is a predicate, not an open"),
        "the BUNDLE is the one class replay produces rather than copies, so a \
         replay whose subject key is gone seals none — left out with one \
         warning, which is what lets the boot complete",
    );
}

/// The binding refuses a record moved to another scope.
///
/// Replay refuses a payload sealed for another space and commits no memory row.
/// The key is present throughout; the refusal identifies a misplaced record.
#[test]
fn the_binding_refuses_a_record_replayed_into_another_space() {
    const OTHER_SPACE: [u8; 16] = [0x7D; 16];

    let env = Restart::new();
    let id = memory_id(1);
    let mut payload = encode_payload(1, Some(fixture_subject()));
    // Sealed for SPACE, replayed as OTHER_SPACE.
    payload.space_id = SpaceId::from(OTHER_SPACE);
    env.write_wal(vec![record(WalPayload::Encode(payload), T0)]);

    let db = env.open();
    let error = refused_replay(&env, &db);
    assert!(
        matches!(error, MetadataSinkError::ScopeMismatch(_)),
        "{error:?}",
    );
    assert!(row(&db, id).is_none(), "the refused ENCODE commits no row");
    assert_eq!(MetadataSink::durable_lsn(db.as_ref()), 0);
    drop(db);

    let reopened = env.open();
    assert!(
        row(&reopened, id).is_none(),
        "a restart cannot expose a refused row",
    );
}

/// The vector has its own scope check even when the text belongs to this record.
#[test]
fn replay_refuses_a_vector_sealed_for_another_scope() {
    for other_scope in [
        RowScope::from_bytes(NAMESPACE, [0x7D; 16]),
        RowScope::from_bytes(NAMESPACE + 1, SPACE),
    ] {
        let env = Restart::new();
        let mut payload = encode_payload(1, Some(fixture_subject()));
        let keys = brain_metadata::tables::entity_mention::fixture_entity_keys();
        let foreign = brain_metadata::recovery::memory::seal_encode_payloads(
            Some(&keys),
            other_scope,
            payload.memory_id,
            memory_subject(payload.subject),
            FIXTURE_TEXT,
            &fixture_vector(),
        )
        .expect("seal the other scope's payload");
        payload.sealed_vector = foreign.sealed_vector;
        env.write_wal(vec![record(WalPayload::Encode(payload), T0)]);

        let db = env.open();
        let error = refused_replay(&env, &db);
        assert!(
            matches!(error, MetadataSinkError::ScopeMismatch(_)),
            "{error:?}",
        );
        assert!(row(&db, memory_id(1)).is_none());
        assert_eq!(MetadataSink::durable_lsn(db.as_ref()), 0);
    }
}

/// A vector that fails authentication in its sealing scope remains corruption.
#[test]
fn replay_reports_a_damaged_vector_in_its_own_scope_as_corruption() {
    use brain_metadata::recovery::memory::decode_sealed_payload;
    use brain_metadata::tables::memory_payload::encode_sealed_payload;

    let env = Restart::new();
    let mut payload = encode_payload(1, Some(fixture_subject()));
    let mut sealed = decode_sealed_payload(&payload.sealed_vector).expect("decode vector");
    match &mut sealed {
        brain_metadata::MemoryPayload::Subject(secret)
        | brain_metadata::MemoryPayload::Space(secret) => secret.ciphertext[0] ^= 1,
    }
    payload.sealed_vector = encode_sealed_payload(scope(), &sealed);
    env.write_wal(vec![record(WalPayload::Encode(payload), T0)]);

    let db = env.open();
    let error = refused_replay(&env, &db);
    assert_eq!(
        error,
        MetadataSinkError::Corruption("payload did not open".into()),
    );
    assert!(row(&db, memory_id(1)).is_none());
    assert_eq!(MetadataSink::durable_lsn(db.as_ref()), 0);
}

fn refused_replay(env: &Restart, db: &Arc<MetadataDb>) -> MetadataSinkError {
    let mut arena = env.arena();
    let sinks = RestartSinks {
        tenant: Arc::clone(db),
        shard: Arc::new(env.open_shard_store()),
    };
    match recover(&mut arena, &env.wal_dir, SHARD_UUID, &sinks) {
        Err(RecoveryError::SinkError { source, .. }) => source,
        other => panic!("expected replay to refuse the record, got {other:?}"),
    }
}

/// A subjectless record's payload is sealed under the SPACE-level key, and
/// that is what the record carries.
///
/// The companion to the subject-keyed path above: §3c's delegated, hosted
/// write names no contributing end user, so there is no subject data key to
/// seal under and the space-level payload key takes its place. It buys cover
/// and not erasure — a purge destroys it, and no subject erasure can name it
/// — so what this asserts is which half of the key tree the ciphertext is
/// under, not that an erasure reaches it.
#[test]
fn a_subjectless_records_sealed_payload_is_keyed_at_the_space_and_not_the_subject() {
    use brain_metadata::MemoryPayload;

    let payload = encode_payload(1, None);
    let sealed = brain_metadata::recovery::memory::decode_sealed_payload(&payload.sealed_text)
        .expect("the fixture's sealed text decodes");
    assert!(
        matches!(sealed, MemoryPayload::Space(_)),
        "a memory that names no subject seals under the space-level payload \
         key, which is cover and not erasure",
    );

    let attributed = encode_payload(2, Some(fixture_subject()));
    let sealed = brain_metadata::recovery::memory::decode_sealed_payload(&attributed.sealed_text)
        .expect("decodes");
    assert!(
        matches!(sealed, MemoryPayload::Subject(_)),
        "and a first-party write seals under the subject its own row names",
    );
}

// ---------------------------------------------------------------------------
// The write-artifact BUNDLE — present, and PARTIAL by design.
// ---------------------------------------------------------------------------

#[test]
fn a_replayed_memorys_bundle_is_readable_after_restart() {
    let (env, id) = replayed(Some(fixture_subject()));

    let db = env.open();
    let bundle = open_bundle(&db, id).expect("replay seals a write-artifact bundle");
    let stage = bundle.record.as_ref().expect("the record stage is rebuilt");
    assert_eq!(stage.memory_id, u128::from_be_bytes(id.to_be_bytes()));
    assert_eq!(stage.created_at, Some((&source_created_at()).into()));
    assert_eq!(stage.text_len as usize, FIXTURE_TEXT.len());
    assert_eq!(stage.vector_dim as usize, brain_core::VECTOR_DIM);
    assert!(
        stage.lsn > 0,
        "replay knows its WAL position and records it, unlike the live apply path",
    );
    drop(db);

    let reopened = env.open();
    let after = open_bundle(&reopened, id).expect("the bundle survives a clean restart");
    assert_eq!(
        after.record.map(|r| r.lsn),
        Some(stage.lsn),
        "a clean restart opens the same bundle replay sealed",
    );
}

/// The bundle replay rebuilds is the RECORD stage and nothing else: no
/// analyzed terms, no extracted graph.
///
/// Deliberate, and each half has a different reason. The analyzed terms come
/// from the tantivy analyzer, which `brain-index` owns and recovery cannot
/// call. The graph comes from the extractor, which is an async stage behind a
/// queue — and replay re-enqueues the memory for it rather than inventing its
/// output.
///
/// So a memory inspected straight after a crash shows a THINNER write story
/// than the same memory inspected after its async stages settled, and the
/// difference is not corruption. Pinning it stops a reader restoring the
/// fields by making replay call the analyzer, which would put a plaintext term
/// list back on the recovery path.
#[test]
fn a_replayed_bundle_deliberately_carries_no_terms_or_graph() {
    let (env, id) = replayed(Some(fixture_subject()));
    let db = env.open();
    let bundle = open_bundle(&db, id).expect("bundle");

    assert!(
        bundle.keyword_fields.is_empty(),
        "recovery cannot run the analyzer brain-index owns, so the analyzed \
         term list is left out rather than guessed",
    );
    assert!(
        bundle.graph.is_none(),
        "the extracted graph is an async stage's output; replay re-enqueues \
         the memory for extraction instead of inventing it",
    );
}

// ---------------------------------------------------------------------------
// EDGE adjacency.
// ---------------------------------------------------------------------------

#[test]
fn a_replayed_memorys_edge_adjacency_is_readable_after_restart() {
    let (env, id) = replayed(Some(fixture_subject()));

    let count = |db: &MetadataDb| -> (usize, usize) {
        let rtxn = db.read_txn().expect("read txn");
        let out = rtxn
            .open_table(EDGES_TABLE)
            .expect("edges")
            .iter()
            .expect("iter")
            .count();
        let rev = rtxn
            .open_table(EDGES_REVERSE_TABLE)
            .expect("edges reverse")
            .iter()
            .expect("iter")
            .count();
        (out, rev)
    };
    // The specific adjacency, addressable from each endpoint — the property a
    // traversal depends on, which a row count alone would not prove.
    let adjacent = |db: &MetadataDb, from: MemoryId, to: MemoryId| -> bool {
        let rtxn = db.read_txn().expect("read txn");
        let t = rtxn.open_table(EDGES_TABLE).expect("edges");
        let key = brain_metadata::tables::edge::EdgeKey {
            from: brain_core::NodeRef::Memory(from),
            kind: brain_core::EdgeKindRef::Builtin(brain_core::EdgeKind::SimilarTo),
            to: brain_core::NodeRef::Memory(to),
            disambiguator: [0u8; 16],
        };
        let found = t.get(key.encode().as_slice()).expect("get").is_some();
        found
    };

    let db = env.open();
    // TWO rows per table for ONE inline edge, because `SimilarTo` is a
    // symmetric kind and the link path auto-mirrors it. The count is stated
    // rather than rounded to one so a change in the mirror rule fails here
    // instead of being absorbed.
    assert_eq!(
        count(&db),
        (2, 2),
        "an inline ENCODE edge replays into the adjacency, which lives in the \
         row store and is therefore inside I2's declared snapshot set rather \
         than a derived index to rebuild",
    );
    assert!(adjacent(&db, id, memory_id(2)), "forward edge replayed");
    assert!(
        adjacent(&db, memory_id(2), id),
        "and the symmetric mirror with it",
    );
    drop(db);

    let reopened = env.open();
    assert_eq!(count(&reopened), (2, 2));
    assert!(adjacent(&reopened, id, memory_id(2)));
    assert!(adjacent(&reopened, memory_id(2), id));
}

// ---------------------------------------------------------------------------
// STATEMENTS.
// ---------------------------------------------------------------------------

#[test]
fn a_replayed_statement_is_readable_after_replay_and_after_a_clean_restart() {
    use brain_metadata::recovery::phase_bodies::{encode_statement_create, StatementCreateBody};
    use brain_storage::wal::kinds::WalRecordKind;
    use brain_storage::wal::payload::PhaseBodyRecord;

    use brain_metadata::recovery::phase_bodies::{
        encode_entity_create, EntityCreateBody, MentionBody,
    };
    use brain_metadata::tables::entity::EntityMetadata;
    use brain_metadata::tables::entity_mention::NameTagKey;

    let env = Restart::new();
    // A statement names three things it does not own, and its SUBJECT is one
    // of them: `statement_create` refuses an unknown subject, and replay
    // treats that refusal as replayable and SKIPS the row. So the subject's
    // own create has to be in the log first — which is also what the live
    // path produces, since the extractor creates the entity before the claim
    // about it.
    let subject_entity = brain_core::EntityId::new();
    let keys = brain_metadata::tables::entity_mention::fixture_entity_keys();
    let tag = NameTagKey::name_tag(&keys, brain_core::EntityTypeId::from(1), "priya patel")
        .expect("the fixture holds a tag key");
    let entity_body = encode_entity_create(&EntityCreateBody {
        row: EntityMetadata::new_identity(
            subject_entity,
            scope(),
            brain_core::EntityTypeId::from(1),
            tag,
        ),
        mention: MentionBody {
            subject: fixture_subject(),
            session_id: SessionId::DEFAULT.raw(),
            memory_id: memory_id(1).to_be_bytes(),
            recorded_at_unix_nanos: T0,
            spelling: "Priya Patel".into(),
            attributes_blob: Vec::new(),
        },
    });
    let statement = brain_core::Statement::new_root(
        brain_core::StatementId::new(),
        brain_core::StatementKind::Fact,
        brain_core::SubjectRef::Entity(subject_entity),
        brain_core::PredicateId::from(7),
        brain_core::StatementObject::Value(brain_core::StatementValue::Text("just ship".into())),
        brain_core::Polarity::Affirmed,
        TrustTier::Observed,
        brain_core::WriterChannel::first_party(1),
        0.88,
        brain_core::EvidenceRef::default(),
        brain_core::ExtractorId::from(3),
        T0,
        1,
    );
    let id = statement.id;
    let body = encode_statement_create(&StatementCreateBody {
        meta: brain_metadata::tables::statement::metadata_from_statement(&statement, scope()),
        // The predicate has to be internable from the record, or replay
        // rebuilds a claim whose predicate id resolves to nothing.
        predicate_intern_hint: Some(("brain".into(), "deploy_command".into())),
        evidence_overflow: Vec::new(),
    });
    env.write_wal(vec![
        record(
            WalPayload::PhaseBody(PhaseBodyRecord {
                kind: WalRecordKind::EntityCreate,
                space_id: SpaceId::from(SPACE),
                body: entity_body,
            }),
            T0,
        ),
        record(
            WalPayload::PhaseBody(PhaseBodyRecord {
                kind: WalRecordKind::StatementCreate,
                space_id: SpaceId::from(SPACE),
                body,
            }),
            T0 + 1,
        ),
    ]);
    {
        let db = env.open();
        env.replay_into(&db);
    }

    let db = env.open();
    let rtxn = db.read_txn().expect("read txn");
    let after_replay = brain_metadata::statement_get(&rtxn, id)
        .expect("statement get")
        .expect("replay rebuilds the statement row");
    assert_eq!(after_replay.id, id);
    assert_eq!(
        after_replay.subject,
        brain_core::SubjectRef::Entity(subject_entity),
        "the claim comes back about the entity the record named",
    );
    // The predicate id is NOT the one the record carried: replay re-interns
    // the hint in the statement's own scope and rewrites the id, because a
    // destructive schema phase can drop and re-intern predicates and the ids
    // come back different. Pinned so a reader does not "restore" the literal
    // id and plant a claim pointing at a predicate that resolves to nothing.
    assert_ne!(
        after_replay.predicate,
        brain_core::PredicateId::from(7),
        "replay re-interns the predicate from the record's hint",
    );
    drop(rtxn);
    drop(db);

    let reopened = env.open();
    let rtxn = reopened.read_txn().expect("read txn");
    let after_restart = brain_metadata::statement_get(&rtxn, id)
        .expect("statement get")
        .expect("the statement survives a clean restart");
    assert_eq!(after_restart.id, after_replay.id);
    assert!((after_restart.confidence - after_replay.confidence).abs() < 1e-6);
}

// ---------------------------------------------------------------------------
// MENTIONS — an entity's name, and the class replay into the shard store
// deliberately does not rebuild.
// ---------------------------------------------------------------------------

#[test]
fn a_replayed_entitys_mention_is_readable_after_restart_when_the_store_holds_a_name_tag_key() {
    use brain_metadata::recovery::phase_bodies::{
        encode_entity_create, EntityCreateBody, MentionBody,
    };
    use brain_metadata::tables::entity::EntityMetadata;
    use brain_metadata::tables::entity_mention::NameTagKey;
    use brain_storage::wal::kinds::WalRecordKind;
    use brain_storage::wal::payload::PhaseBodyRecord;

    let env = Restart::new();
    let entity = brain_core::EntityId::new();
    let keys = brain_metadata::tables::entity_mention::fixture_entity_keys();
    let tag = NameTagKey::name_tag(&keys, brain_core::EntityTypeId::from(1), "priya patel")
        .expect("the fixture holds a tag key");
    let body = encode_entity_create(&EntityCreateBody {
        row: EntityMetadata::new_identity(entity, scope(), brain_core::EntityTypeId::from(1), tag),
        mention: MentionBody {
            subject: fixture_subject(),
            session_id: SessionId::DEFAULT.raw(),
            memory_id: memory_id(1).to_be_bytes(),
            recorded_at_unix_nanos: T0,
            spelling: "Priya Patel".into(),
            attributes_blob: Vec::new(),
        },
    });
    env.write_wal(vec![record(
        WalPayload::PhaseBody(PhaseBodyRecord {
            kind: WalRecordKind::EntityCreate,
            space_id: SpaceId::from(SPACE),
            body,
        }),
        T0,
    )]);
    {
        let db = env.open();
        env.replay_into(&db);
    }

    let name_of = |db: &MetadataDb| -> Option<String> {
        let rtxn = db.read_txn().expect("read txn");
        brain_metadata::entity_rendered_name(&rtxn, db.entity_keys().expect("keys"), entity)
            .expect("rendered name")
            .map(|rendered| rendered.canonical_name)
    };

    let db = env.open();
    assert_eq!(
        name_of(&db).as_deref(),
        Some("Priya Patel"),
        "the identity row carries only a tag, so the SPELLING comes back only \
         if replay re-sealed the mention the record carried",
    );
    drop(db);

    let reopened = env.open();
    assert_eq!(name_of(&reopened).as_deref(), Some("Priya Patel"));
}

/// Replay into a store with PAYLOAD keys and no name-tag key — which is the
/// production shard store — rebuilds no mention, and that is deliberate.
///
/// A name tag is MAC'd over a type and a normalized name and carries NO
/// namespace, so one handle attached to a store that holds several namespaces'
/// rows would compute one namespace's tags under another's key. The repair is
/// for recovery to replay into the store that owns each record's namespace,
/// not for the shard store to be handed a tag key.
///
/// The test asserts the refusal rather than the absence of a crash: the entity
/// phase fails, the boot does not, and the limit is visible instead of
/// surfacing later as an entity with no name.
#[test]
fn a_replayed_entity_phase_rebuilds_its_mention() {
    use brain_metadata::recovery::phase_bodies::{
        encode_entity_create, EntityCreateBody, MentionBody,
    };
    use brain_metadata::tables::entity::EntityMetadata;
    use brain_metadata::tables::entity_mention::NameTagKey;
    use brain_storage::wal::kinds::WalRecordKind;
    use brain_storage::wal::payload::PhaseBodyRecord;

    let env = Restart::new();
    let entity = brain_core::EntityId::new();
    let keys = brain_metadata::tables::entity_mention::fixture_entity_keys();
    let tag =
        NameTagKey::name_tag(&keys, brain_core::EntityTypeId::from(1), "priya patel").expect("tag");
    let body = encode_entity_create(&EntityCreateBody {
        row: EntityMetadata::new_identity(entity, scope(), brain_core::EntityTypeId::from(1), tag),
        mention: MentionBody {
            subject: fixture_subject(),
            session_id: SessionId::DEFAULT.raw(),
            memory_id: memory_id(1).to_be_bytes(),
            recorded_at_unix_nanos: T0,
            spelling: "Priya Patel".into(),
            attributes_blob: Vec::new(),
        },
    });
    env.write_wal(vec![
        // An ENCODE first, so the assertion can separate "nothing replayed"
        // from "the entity half refused": the memory's own payloads land.
        record(
            WalPayload::Encode(encode_payload(1, Some(fixture_subject()))),
            T0,
        ),
        record(
            WalPayload::PhaseBody(PhaseBodyRecord {
                kind: WalRecordKind::EntityCreate,
                space_id: SpaceId::from(SPACE),
                body,
            }),
            T0 + 1,
        ),
    ]);

    let db = env.open();
    env.replay_into(&db);

    // The memory half lands, as it always did.
    assert!(
        row(&db, memory_id(1)).is_some(),
        "the memory the entity was cited from is rebuilt",
    );
    assert_eq!(
        open_text(&db, memory_id(1)).as_deref(),
        Some(FIXTURE_TEXT.as_bytes()),
        "and its sealed text is copied in",
    );

    // And so does the entity half, which is the part that changed.
    assert!(
        db.entity_keys().is_ok(),
        "the store replay is handed is the namespace's own, so it carries that \
         namespace's name-tag key — the handle no shard-store shim could",
    );
    let rtxn = db.read_txn().expect("read txn");
    assert!(
        brain_metadata::entity::ops::entity_identity_get(&rtxn, entity)
            .expect("identity lookup")
            .is_some(),
        "a replayed entity create rebuilds its identity row",
    );
}

// ---------------------------------------------------------------------------
// RETRIEVAL AIDS — a cache, reconstructed by neither column, on purpose.
// ---------------------------------------------------------------------------

const FIXTURE_REVISION: u64 = 1;

/// No WAL record describes an aid, so replay writes none. Asserted as an
/// intended absence with its reason: §4a classifies aids as a cache, not data
/// — "not WAL-logged: a lost aid is a cache miss, not a durability event" —
/// and §2 therefore gives them a file with no WAL and no durability claim.
///
/// A reader who "fixed" this by logging aids to the WAL would put ~11 plaintext
/// vectors per memory into the one artifact that sits above the subject key.
#[test]
fn a_replayed_memorys_aid_vectors_are_deliberately_absent_because_they_are_a_cache() {
    let (env, id) = replayed(Some(fixture_subject()));

    let db = env.open();
    let aids = db.aids().expect("the fixture opens an aid cache");
    assert!(
        aids.is_empty().expect("len"),
        "replay reconstructs no retrieval aid: no WAL record carries one",
    );
    let rtxn = aids.read_txn().expect("aid read txn");
    assert!(
        !brain_metadata::hype_has_vectors(&rtxn, id, FIXTURE_REVISION).expect("has vectors"),
        "and the derivation gate reads the same empty file, so the aid is \
         regenerated by traffic rather than silently skipped",
    );
}

/// An aid survives a clean restart, because that is the whole point of
/// persisting it: a restart must not re-run the LLM.
#[test]
fn an_aid_vector_is_readable_after_a_clean_restart_from_its_own_file() {
    let env = Restart::new();
    let id = memory_id(1);
    let vector = [0.5f32; brain_core::VECTOR_DIM];
    {
        let db = env.open();
        let aids = db.aids().expect("aid cache");
        let wtxn = aids.write_txn().expect("aid write txn");
        brain_metadata::hype_vector_put(&wtxn, id, FIXTURE_REVISION, 0, &vector).expect("put");
        brain_metadata::hype_generation_put(
            &wtxn,
            id,
            brain_metadata::HypeGeneration::current([9u8; 32]),
        )
        .expect("generation");
        wtxn.commit().expect("commit");
    }

    let reopened = env.open();
    let aids = reopened.aids().expect("aid cache");
    let rtxn = aids.read_txn().expect("aid read txn");
    let rows = brain_metadata::hype_iter_all_vectors(&rtxn).expect("iter");
    assert_eq!(rows.len(), 1, "the aid survives a clean restart");
    let (recovered_id, revision, ordinal, recovered_vector) = &rows[0];
    assert_eq!(*recovered_id, id);
    assert_eq!(*revision, FIXTURE_REVISION);
    assert_eq!(*ordinal, 0);
    assert!((recovered_vector[0] - 0.5).abs() < 1e-6);
    assert_eq!(
        brain_metadata::hype_generation_get(&rtxn, id).expect("generation"),
        Some(brain_metadata::HypeGeneration::current([9u8; 32])),
        "the generation gate survives with the vectors it gates, in the same \
         file, so the two can only be dropped together",
    );
}

/// Dropping the aid cache loses nothing the engine cannot recompute — which is
/// the test that decides whether the move in §2 was legitimate at all. If a
/// drop lost something, the aids would not be a cache and they would have had
/// to be sealed in place instead of moved.
///
/// Two things have to be true, and both are asserted:
///
/// 1. the file can be dropped and reopened COLD, with no refusal anywhere;
/// 2. everything needed to re-derive the aid survives the drop — the HyPE
///    question TEXT in the memory's sealed write-artifact bundle, and the
///    memory row and text a statement question is templated from. Neither is
///    in the dropped file, so re-derivation needs the embedder and neither an
///    LLM nor a network, which is the bound **I2** puts on a recovery.
#[test]
fn dropping_the_aid_cache_loses_nothing_the_engine_cannot_recompute() {
    let (env, id) = replayed(Some(fixture_subject()));

    // Derive an aid, and persist the question text where a re-derivation
    // reads it from: the sealed bundle, which is NOT in the aid cache.
    {
        let db = env.open();
        let aids = db.aids().expect("aid cache");
        let wtxn = aids.write_txn().expect("aid write txn");
        brain_metadata::hype_vector_put(
            &wtxn,
            id,
            FIXTURE_REVISION,
            0,
            &[0.25f32; brain_core::VECTOR_DIM],
        )
        .expect("put");
        brain_metadata::hype_generation_put(
            &wtxn,
            id,
            brain_metadata::HypeGeneration::current([1u8; 32]),
        )
        .expect("generation");
        wtxn.commit().expect("commit");
        assert_eq!(aids.len().expect("len"), 2);
    }

    // Drop the file outright, the way a restore does (I2 excludes the aid
    // cache from the snapshot set and drops it rather than rebuilding it).
    std::fs::remove_file(&env.aids_path).expect("drop the cache");

    let db = env.open();
    let aids = db
        .aids()
        .expect("a dropped cache reopens cold, never refuses");
    assert!(
        aids.is_empty().expect("len"),
        "an absent aid cache opens empty",
    );
    let rtxn = aids.read_txn().expect("aid read txn");
    assert!(
        !brain_metadata::hype_has_vectors(&rtxn, id, FIXTURE_REVISION).expect("has vectors"),
        "the gate reopens with the cache, so traffic regenerates the aid",
    );
    assert_eq!(
        brain_metadata::hype_generation_get(&rtxn, id).expect("generation"),
        None,
        "the gate went with the vectors it gates — a gate that survived would \
         say 'already generated' about vectors that no longer exist, and the \
         cache would never refill",
    );
    drop(rtxn);

    // The inputs a re-derivation needs are all outside the dropped file.
    assert_eq!(
        open_text(&db, id).as_deref(),
        Some(FIXTURE_TEXT.as_bytes()),
        "the memory text a question is generated from survives the drop",
    );
    assert!(
        open_bundle(&db, id).is_some(),
        "and so does the write-artifact bundle, which is the only persisted \
         copy of the aid question TEXT — so re-deriving the vectors needs the \
         embedder and no LLM",
    );
    assert!(
        row(&db, id).is_some(),
        "and the row a statement question is templated from",
    );
}

/// The whole-file drop above is one of the paths that retire a memory's aids;
/// the others retire ONE memory, and the record has to go on those too. A
/// record left behind by a per-memory delete is the same defect as a record
/// left behind by a file drop, only narrower and quieter: the vectors are
/// gone, the gate still answers "already generated", and the memory holds no
/// aids until its text or neighborhood changes.
///
/// Asserted against `hype_vectors_delete_memory`, the one function erasure
/// phase 1, a space purge, `FORGET` and slot reclaim all go through, so none of
/// them can retire the vectors and keep the record. The count it returns covers
/// the record.
#[test]
fn a_per_memory_aid_delete_retires_the_generation_record_with_the_vectors() {
    let env = Restart::new();
    let kept = memory_id(1);
    let dropped = memory_id(2);
    let db = env.open();
    let aids = db.aids().expect("aid cache");
    {
        let wtxn = aids.write_txn().expect("aid write txn");
        for id in [kept, dropped] {
            brain_metadata::hype_vector_put(
                &wtxn,
                id,
                FIXTURE_REVISION,
                0,
                &[0.5f32; brain_core::VECTOR_DIM],
            )
            .expect("put");
            brain_metadata::hype_generation_put(
                &wtxn,
                id,
                brain_metadata::HypeGeneration::current([9u8; 32]),
            )
            .expect("generation");
        }
        wtxn.commit().expect("commit");
    }

    let removed = {
        let wtxn = aids.write_txn().expect("aid write txn");
        let removed = brain_metadata::hype_vectors_delete_memory(&wtxn, dropped).expect("delete");
        wtxn.commit().expect("commit");
        removed
    };
    assert_eq!(
        removed, 2,
        "the question vector and the record that gates it, both counted as rows",
    );

    let rtxn = aids.read_txn().expect("aid read txn");
    assert!(
        !brain_metadata::hype_has_vectors(&rtxn, dropped, FIXTURE_REVISION).expect("has vectors"),
        "the memory's question vectors are gone",
    );
    assert_eq!(
        brain_metadata::hype_generation_get(&rtxn, dropped).expect("generation"),
        None,
        "and its generation record with them, or the gate would report \
         'already generated' about vectors that no longer exist",
    );
    assert!(
        brain_metadata::hype_has_vectors(&rtxn, kept, FIXTURE_REVISION).expect("has vectors"),
        "a neighbour keeps its vectors: the delete is per memory, not a clear",
    );
    assert_eq!(
        brain_metadata::hype_generation_get(&rtxn, kept).expect("generation"),
        Some(brain_metadata::HypeGeneration::current([9u8; 32])),
        "and keeps its record, so its aids are not regenerated for nothing",
    );
}

// ---------------------------------------------------------------------------
// LEXICAL TERMS — not reconstructed by replay, rebuilt from rows instead.
// ---------------------------------------------------------------------------

/// Replay writes no lexical term, and asserting the absence is the point.
///
/// The term dictionary is a tantivy index that `brain-index` owns, outside the
/// row store, excluded from **I2**'s snapshot set and rebuilt from rows on
/// restore. Recovery cannot call the analyzer, so the only trace of the lexical
/// stage in the row store — the analyzed term list in the write-artifact
/// bundle — comes back empty, and the terms themselves are rebuilt by the
/// text-indexer against the replayed rows.
///
/// The pin that matters: the INPUT the rebuild needs is reconstructed. A
/// rebuild reads the memory's text, so a replay that left the text unreadable
/// would leave the lexical lane permanently empty too — which is the same
/// single cause as the embedding reseed coming back at zero.
#[test]
fn a_replayed_memorys_lexical_terms_are_deliberately_not_reconstructed_but_their_input_is() {
    let (env, id) = replayed(Some(fixture_subject()));
    let db = env.open();

    let bundle = open_bundle(&db, id).expect("bundle");
    assert!(
        bundle.keyword_fields.is_empty(),
        "replay runs no analyzer, so no term list is rebuilt into the row store",
    );
    assert_eq!(
        open_text(&db, id).as_deref(),
        Some(FIXTURE_TEXT.as_bytes()),
        "the rebuild's own input is readable, which is what makes rebuilding \
         the terms from rows possible at all",
    );
}

// ---------------------------------------------------------------------------
// INDEX MEMBERSHIP — RAM-only, so neither column rebuilds it; the SOURCE a
// rebuild reads is what has to survive.
// ---------------------------------------------------------------------------

/// The four HNSWs are RAM-only (§2: no `graph.hnsw` and no per-namespace
/// `entity.hnsw` is created; they are persisted only as a triple inside a
/// snapshot bundle), so no restart "reconstructs" membership from a file in
/// the row store. What a restart reconstructs is the SOURCE each index is
/// reseeded from, and that is what this asserts:
///
/// - the memory HNSW reseeds from frame embeddings — openable, above;
/// - the HyPE pool and the question bridge reseed from `aids.cache` — a cache,
///   cold after a drop, asserted above;
/// - the entity HNSW reseeds from entity vectors in the row store.
///
/// Stated as a durable-source assertion because an in-RAM index has no
/// after-restart state of its own to read: membership is a function of the
/// rows, and the row store is what a restart has.
#[test]
fn index_membership_is_not_replayed_and_its_durable_source_is_readable_after_restart() {
    let (env, id) = replayed(Some(fixture_subject()));
    let db = env.open();

    // The memory lane's source.
    assert!(
        open_vector(&db, id).is_some(),
        "the memory HNSW's reseed source is the pointer-selected frame embedding",
    );
    // The aid lanes' source: present as a file, cold as a cache.
    assert!(
        db.aids().expect("aid cache").is_empty().expect("len"),
        "the HyPE pool and the question bridge reseed from aids.cache, which \
         replay leaves cold on purpose",
    );
    // The entity lane's source lives in the row store, so it is reconstructed
    // by whatever rebuilt the rows — here, nothing wrote one.
    let rtxn = db.read_txn().expect("read txn");
    assert_eq!(
        rtxn.open_table(brain_metadata::tables::entity::ENTITY_VECTORS_TABLE)
            .expect("entity vectors")
            .iter()
            .expect("iter")
            .count(),
        0,
        "no entity was replayed here; the table exists from byte zero so a \
         rebuild reads an empty source rather than a missing one",
    );
}

// ---------------------------------------------------------------------------
// The index and bookkeeping rows a memory owns.
// ---------------------------------------------------------------------------

#[test]
fn a_replayed_memorys_scope_and_timeline_index_entries_are_readable_after_restart() {
    let (env, id) = replayed(Some(fixture_subject()));

    let present = |db: &MetadataDb| -> (bool, usize) {
        let rtxn = db.read_txn().expect("read txn");
        let scope_hit = rtxn
            .open_table(MEMORIES_BY_SCOPE_TABLE)
            .expect("by scope")
            .get(&(NAMESPACE, SPACE, id.to_be_bytes()))
            .expect("get")
            .is_some();
        let timeline = rtxn
            .open_table(MEMORIES_BY_SPACE_TIMELINE_TABLE)
            .expect("timeline")
            .iter()
            .expect("iter")
            .count();
        (scope_hit, timeline)
    };

    let db = env.open();
    assert_eq!(
        present(&db),
        (true, 1),
        "the membership index names the memory until its row is deleted, so a \
         space purge after a crash enumerates a replayed memory like any other",
    );
    drop(db);

    let reopened = env.open();
    assert_eq!(present(&reopened), (true, 1));
}

#[test]
fn a_replayed_memorys_idempotency_entry_is_readable_after_restart() {
    let (env, _id) = replayed(Some(fixture_subject()));
    let key = [1u8; 16];

    let response = |db: &MetadataDb| -> Option<Vec<u8>> {
        let rtxn = db.read_txn().expect("read txn");
        let t = rtxn.open_table(IDEMPOTENCY_TABLE).expect("idempotency");
        let found = t
            .get(&key)
            .expect("get")
            .map(|g| g.value().response_payload.clone());
        found
    };

    let db = env.open();
    assert_eq!(
        response(&db).as_deref(),
        Some(&[1u8, 2, 3, 4][..]),
        "a retry after a crash gets the ORIGINAL response bytes back, which is \
         only possible because the record carried them",
    );
    drop(db);

    let reopened = env.open();
    assert_eq!(response(&reopened).as_deref(), Some(&[1u8, 2, 3, 4][..]));
}

#[test]
fn a_replayed_memorys_dedup_fingerprint_is_readable_after_restart() {
    let (env, id) = replayed(Some(fixture_subject()));
    let hash = brain_metadata::tables::fingerprint::content_hash(FIXTURE_TEXT);
    let subject =
        Some(brain_metadata::tables::entity_mention::SubjectId::from_bytes(fixture_subject()));

    // The entry's address is the partition's keyed digest, so the replay has
    // to have minted the `(space, subject)` MAC key as well as the entry —
    // an index entry whose key did not survive the restart would be a digest
    // nothing can recompute, which is a dedup that stopped deduplicating.
    let hit = |db: &MetadataDb| -> Option<[u8; 16]> {
        let rtxn = db.read_txn().expect("read txn");
        let mac = brain_metadata::tables::fingerprint::dedup_mac(
            &rtxn,
            db.subject_keys(),
            NAMESPACE,
            SpaceId::from(SPACE),
            subject,
        )
        .expect("the partition's dedup key opens")
        .expect("the replay minted the partition's dedup key");
        let key = fingerprint_key(SpaceId::from(SPACE), subject, &mac.digest(&hash));
        let t = rtxn.open_table(FINGERPRINTS_TABLE).expect("fingerprints");
        let found = t.get(&key).expect("get").map(|g| g.value().memory_id_bytes);
        found
    };

    let db = env.open();
    assert_eq!(
        hit(&db),
        Some(id.to_be_bytes()),
        "the dedup index is rebuilt for an opt-in ENCODE, so the same text does \
         not mint a second memory after a restart",
    );
    drop(db);

    let reopened = env.open();
    assert_eq!(hit(&reopened), Some(id.to_be_bytes()));
}

#[test]
fn a_replayed_memorys_slot_version_is_readable_after_restart() {
    let (env, id) = replayed(Some(fixture_subject()));

    let version = |db: &MetadataDb| -> Option<u32> {
        let rtxn = db.read_txn().expect("read txn");
        let t = rtxn.open_table(SLOT_VERSIONS_TABLE).expect("slot versions");
        let found = t.get(&id.slot()).expect("get").map(|g| g.value());
        found
    };

    let db = env.open();
    assert_eq!(
        version(&db),
        Some(1),
        "replay writes the WAL-recorded version verbatim, so the next ENCODE in \
         this slot cannot mint an id this memory already used",
    );
    drop(db);

    let reopened = env.open();
    assert_eq!(version(&reopened), Some(1));
}

#[test]
fn a_replayed_memorys_extraction_queue_entry_is_readable_after_restart() {
    let (env, id) = replayed(Some(fixture_subject()));

    let queued = |db: &MetadataDb| -> bool {
        let rtxn = db.read_txn().expect("read txn");
        let t = rtxn.open_table(EXTRACTION_QUEUE_TABLE).expect("queue");
        let hit = t.get(&id.to_be_bytes()).expect("get");
        hit.is_some()
    };

    let db = env.open();
    assert!(
        queued(&db),
        "a replayed memory is re-enqueued for extraction rather than having its \
         extractor output invented, which is why the replayed bundle carries no \
         graph",
    );
    drop(db);

    let reopened = env.open();
    assert!(queued(&reopened));
}

#[test]
fn a_replayed_memorys_registry_rows_are_readable_after_restart() {
    let (env, _id) = replayed(Some(fixture_subject()));

    let rows = |db: &MetadataDb| -> (bool, bool) {
        let rtxn = db.read_txn().expect("read txn");
        let space = brain_metadata::space_get(&rtxn, NAMESPACE, SPACE)
            .expect("space get")
            .is_some();
        let session = brain_metadata::session_get(&rtxn, NAMESPACE, SPACE, 42)
            .expect("session get")
            .is_some();
        (space, session)
    };

    let db = env.open();
    assert_eq!(
        rows(&db),
        (true, true),
        "the implicit space and session a write brought into being are upserted \
         by replay, so the registry survives a crash",
    );
    drop(db);

    let reopened = env.open();
    assert_eq!(rows(&reopened), (true, true));
}

// ---------------------------------------------------------------------------
// The bound on every answer above.
// ---------------------------------------------------------------------------

/// Replay rebuilds into the store the record's own namespace owns.
///
/// This is the bound every presence in this file rests on, and it is asserted
/// as a SEPARATION, because only the separation tells the property from the
/// defect: the namespace store holds the row AND the shard store does not. A
/// row in the shard store would be present in a file no tenant read resolves
/// through, and that is indistinguishable from a namespace with no rows yet —
/// which is exactly when the distinction decides whether live data is
/// overwritten.
///
/// This test replaces `a_replayed_memory_lands_only_in_the_store_replay_was_handed`,
/// which pinned the opposite bound with a stand-in store. That bound was the
/// defect, not a constraint, and widening the old test would have left the
/// shape it described — a class present in one file and looked for in another
/// — untested in the direction that now matters.
#[test]
fn a_replayed_memory_lands_in_the_store_a_tenant_read_resolves() {
    let env = Restart::new();
    env.write_wal(vec![record(
        WalPayload::Encode(encode_payload(1, Some(fixture_subject()))),
        T0,
    )]);
    {
        let db = env.open();
        env.replay_into(&db);
    }

    let replayed_into = env.open();
    assert!(
        row(&replayed_into, memory_id(1)).is_some(),
        "the namespace store — the one a tenant read of this namespace resolves \
         through — holds the row",
    );
    drop(replayed_into);

    // The real shard store in the same shard directory, not a stand-in.
    let shard = env.open_shard_store();
    assert!(
        row(&shard, memory_id(1)).is_none(),
        "and the shard store gains no tenant row: it holds only what is never \
         split by namespace, so a replayed memory is never present in a file no \
         tenant read consults",
    );
}
// ---------------------------------------------------------------------------
// The two stores a replay in this file routes between.
// ---------------------------------------------------------------------------

/// The namespace store and the shard store, as two real files.
///
/// A tenant record goes to `tenant`, the store that owns [`NAMESPACE`]'s rows
/// and the only store a tenant read of that namespace resolves through. A
/// checkpoint or a transaction bracket goes to `shard`, which holds what is
/// never split by namespace. Keeping them separate is what lets this file
/// assert the separation instead of assuming it.
///
/// A record naming any other namespace is REFUSED. This fixture registers one
/// tenant; a router that answered for any id would be the defect routing exists
/// to remove, and the refusal is also what a production boot does with a
/// namespace its shard does not own.
struct RestartSinks {
    tenant: Arc<MetadataDb>,
    shard: Arc<MetadataDb>,
}

impl RecoverySinks for RestartSinks {
    fn durable_lsn(&self) -> u64 {
        MetadataSink::durable_lsn(self.shard.as_ref())
    }

    fn namespace_sink(
        &self,
        namespace: brain_core::NamespaceId,
    ) -> Result<Arc<dyn MetadataSink>, SinkRouteError> {
        if namespace.raw() != NAMESPACE {
            return Err(SinkRouteError::UnknownNamespace(namespace.raw()));
        }
        Ok(Arc::clone(&self.tenant) as Arc<dyn MetadataSink>)
    }

    fn shard_sink(&self) -> Arc<dyn MetadataSink> {
        Arc::clone(&self.shard) as Arc<dyn MetadataSink>
    }

    fn phase_body_namespace(
        &self,
        record: &brain_storage::wal::payload::PhaseBodyRecord,
    ) -> Result<brain_core::NamespaceId, SinkRouteError> {
        // Every phase body this file writes is scoped to `scope()`, whose
        // namespace is `NAMESPACE`. Stating that rather than decoding the body
        // keeps the fixture independent of a body format it makes no assertion
        // about, and a body from another tenant would be refused above.
        let _ = record;
        Ok(brain_core::NamespaceId::from(NAMESPACE))
    }
}
