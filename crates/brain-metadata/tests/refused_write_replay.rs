//! Replaying a write the engine refused, end to end through the real WAL.
//!
//! The WAL journals a write ATTEMPT before the apply rules on whether the
//! write is legal. A request the engine answered with a refusal is therefore
//! in the log exactly like one it answered with an ack, and the next boot
//! replays it. The criterion for every scenario here is the boot that
//! completes: a refusal the engine already handled correctly must never be
//! the reason a shard will not start.
//!
//! A space key is destroyed by a purge and is never re-minted — the
//! destruction is a signed record and a re-created space is a new identity
//! with a new id. So a replayed record naming a purged space names an effect
//! nothing can ever produce. Replay files the same refusal the write path
//! filed, advances the LSN, and commits.
//!
//! The tolerance is exactly that narrow. A redb fault, a missing keystore and
//! a handle keying a different space all say the substrate is wrong rather
//! than that the effect is impossible, and recovery still refuses to come up
//! on them.
//!
//! Replay routes each record to the store that owns its namespace. These
//! scenarios are about what a replay reconstructs, so they route every
//! namespace to the one store under test — see `OneStore` at the end of this
//! file. `restart_reconstruction.rs` is the file that asserts the separation.

use redb::ReadableTable;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use brain_core::{MemoryKind, SessionId, SpaceId};
use brain_metadata::recovery::phase_bodies::{
    encode_schema_update, encode_session_create, encode_space_create, SchemaUpdateBody,
    SessionCreateBody, SpaceCreateBody,
};
use brain_metadata::schema::store::{schema_get, schema_upload};
use brain_metadata::tables::memory::MEMORIES_TABLE;
use brain_metadata::tables::next_lsn::NEXT_LSN_TABLE;
use brain_metadata::tables::scope::{DeclScope, SPACE_BASE};
use brain_metadata::{
    keystore_names, space_delete_registry, space_get, InMemorySpaceKeys, MetadataDb, RowScope,
    SpaceKeyError, SpaceKeys, SpacePurgeReport,
};
use brain_storage::arena::file::ArenaFile;
use brain_storage::recovery::{
    recover, MetadataSink, MetadataSinkError, RecoveryError, RecoveryReport, RecoverySinks,
    SinkRouteError, WalTail,
};
use brain_storage::wal::kinds::WalRecordKind;
use brain_storage::wal::payload::{
    CheckpointBeginPayload, CheckpointEndPayload, EncodePayload, PhaseBodyRecord, WalPayload,
};
use brain_storage::wal::record::{Lsn, WalRecord};
use brain_storage::wal::wal::Wal;
use brain_storage::wal::WalConfig;

// ---------------------------------------------------------------------------
// Test environment.
// ---------------------------------------------------------------------------

const SHARD_UUID: [u8; 16] = [0xAB; 16];
const ARENA_CAPACITY_SLOTS: u64 = 64;
const T0: u64 = 1_700_000_000_000_000_000;
const NOW_MS: u64 = 1_700_000_000_000;

/// The tenant whose space stands through the whole log.
const SURVIVOR: u8 = 1;
/// The tenant whose space is purged halfway through the log.
const PURGED: u8 = 2;
/// A tenant that first appears after the purge, so its records prove the rest
/// of the log still applies.
const NEWCOMER: u8 = 3;

struct Env {
    _temp: tempfile::TempDir,
    arena_path: PathBuf,
    wal_dir: PathBuf,
    meta_path: PathBuf,
    space_keys: Arc<dyn SpaceKeys + Send + Sync>,
}

impl Env {
    /// An environment whose key source mints and destroys the way a
    /// deployment's keystore does.
    fn new() -> Self {
        Self::with_space_keys(Arc::new(InMemorySpaceKeys::new()))
    }

    /// An environment whose key source the caller chose, so a scenario can
    /// make one space refuse for a reason a purge did not cause.
    fn with_space_keys(space_keys: Arc<dyn SpaceKeys + Send + Sync>) -> Self {
        let temp = tempfile::tempdir().unwrap();
        let arena_path = temp.path().join("arena.bin");
        let wal_dir = temp.path().join("wal");
        let meta_path = temp.path().join("metadata.redb");
        Self {
            _temp: temp,
            arena_path,
            wal_dir,
            meta_path,
            space_keys,
        }
    }

    /// Write `records` to a fresh WAL in this env, then cleanly shut down.
    /// Hosts the async WAL ops on a per-call Glommio executor.
    fn write_wal_records(&self, records: Vec<WalRecord>) {
        let wal_dir = self.wal_dir.clone();
        glommio::LocalExecutorBuilder::default()
            .name("refused-write-wal")
            .spawn(move || async move {
                let wal = Wal::create(&wal_dir, SHARD_UUID).await.expect("create wal");
                for r in records {
                    wal.append(r).await.expect("append");
                }
                wal.shutdown().await.expect("shutdown");
            })
            .expect("spawn")
            .join()
            .expect("join");
    }

    /// Append `records` to the WAL this env already holds, resuming at the
    /// position the previous boot recovered to. This is the second half of
    /// the log: the writes a tenant made after the purge.
    fn append_wal_records(&self, records: Vec<WalRecord>, next_lsn: u64, tail: WalTail) {
        let wal_dir = self.wal_dir.clone();
        glommio::LocalExecutorBuilder::default()
            .name("refused-write-wal-resume")
            .spawn(move || async move {
                let wal =
                    Wal::open_existing(&wal_dir, SHARD_UUID, next_lsn, tail, WalConfig::default())
                        .await
                        .expect("reopen wal");
                for r in records {
                    wal.append(r).await.expect("append");
                }
                wal.shutdown().await.expect("shutdown");
            })
            .expect("spawn")
            .join()
            .expect("join");
    }

    /// Open the metadata store against this env's key source.
    ///
    /// The key source is shared with the test, so a purge the test drives is
    /// the same destruction the store's later replays see.
    fn open_meta(&self) -> Arc<MetadataDb> {
        Arc::new(
            MetadataDb::open(&self.meta_path)
                .expect("open metadata")
                .with_space_keys(Arc::clone(&self.space_keys))
                .with_entity_keys(Arc::new(
                    brain_metadata::tables::entity_mention::fixture_entity_keys(),
                )),
        )
    }

    fn open_arena(&self) -> ArenaFile {
        ArenaFile::open(&self.arena_path, SHARD_UUID, ARENA_CAPACITY_SLOTS).expect("open arena")
    }

    /// Replay this env's WAL onto `meta` — one boot.
    fn boot(&self, meta: &Arc<MetadataDb>) -> Result<RecoveryReport, RecoveryError> {
        let mut arena = self.open_arena();
        recover(&mut arena, &self.wal_dir, SHARD_UUID, &OneStore::of(meta)).map(|(r, _)| r)
    }
}

// ---------------------------------------------------------------------------
// Record-construction helpers.
// ---------------------------------------------------------------------------

fn record(payload: WalPayload, timestamp_ns: u64) -> WalRecord {
    WalRecord::from_typed(Lsn(0), 0, timestamp_ns, 0, &payload)
}

fn mid(slot: u64) -> brain_core::MemoryId {
    brain_core::MemoryId::pack(1, slot, 1)
}

fn aid(byte: u8) -> SpaceId {
    let mut b = [0u8; 16];
    b[15] = byte;
    b.into()
}

fn rid(byte: u8) -> brain_core::RequestId {
    let mut b = [0u8; 16];
    b[15] = byte;
    brain_core::RequestId::from(b)
}

/// The scope tenant `byte`'s rows are sealed and keyed under. One tenant per
/// fixture byte, each in its own namespace, so a purge of one cannot be
/// confused with a purge of another.
fn scope(byte: u8) -> RowScope {
    RowScope::new(brain_core::NamespaceId::from(u32::from(byte)), aid(byte))
}

/// The `(namespace, space)` names the key tree files tenant `byte`'s space
/// key under.
fn key_names(byte: u8) -> (String, String) {
    keystore_names(scope(byte))
}

/// One ENCODE record for tenant `byte`, carrying text and an embedding
/// **sealed by the fixture**.
///
/// The fixture seals because the encode path seals, before the append: the log
/// sits above the subject key, so a plaintext payload there would outlive the
/// destruction of the key every other copy is protected by.
fn encode_payload(slot: u64, byte: u8) -> EncodePayload {
    let keys = brain_metadata::tables::entity_mention::fixture_entity_keys();
    let text = format!("text for memory {slot}");
    let vector = vec![0.0f32; brain_core::VECTOR_DIM];
    let sealed = brain_metadata::recovery::memory::seal_encode_payloads(
        Some(&keys as &dyn brain_metadata::SubjectDataKeys),
        scope(byte),
        mid(slot),
        None,
        &text,
        &vector,
    )
    .expect("the fixture key source holds the space-level payload key");
    EncodePayload {
        memory_id: mid(slot),
        request_id: rid(slot as u8),
        space_id: aid(byte),
        namespace_id: brain_core::NamespaceId::from(u32::from(byte)),
        session_id: SessionId(42),
        kind: MemoryKind::Episodic,
        salience_initial: 0.5,
        embedding_model_fp: [byte; 16],
        sealed_text: sealed.sealed_text,
        text_len: sealed.text_len,
        sealed_vector: sealed.sealed_vector,
        vector_dims: sealed.vector_dims,
        edges: Vec::new(),
        request_hash: [slot as u8; 32],
        response_payload: vec![],
        deduplicate: false,
        content_hash: None,
        occurred_at_unix_nanos: None,
        created_at_unix_nanos: T0,
        subject: None,
        tier: brain_core::TrustTier::Observed as u8,
    }
}

fn encode_record(slot: u64, byte: u8, at: u64) -> WalRecord {
    record(WalPayload::Encode(encode_payload(slot, byte)), at)
}

/// A checkpoint pair that makes `durable_lsn` the given LSN, so the records at
/// or below it are genuinely skipped on the next boot rather than re-applied.
fn checkpoint_records(checkpoint_id: u64, durable_lsn: u64, at: u64) -> Vec<WalRecord> {
    vec![
        record(
            WalPayload::CheckpointBegin(CheckpointBeginPayload {
                checkpoint_id,
                started_at_unix_nanos: at,
            }),
            at,
        ),
        record(
            WalPayload::CheckpointEnd(CheckpointEndPayload {
                checkpoint_id,
                durable_lsn,
                arena_capacity: ARENA_CAPACITY_SLOTS,
            }),
            at + 1,
        ),
    ]
}

fn space_create_record(byte: u8, at: u64) -> WalRecord {
    let s = scope(byte);
    let body = encode_space_create(&SpaceCreateBody {
        namespace_id: s.namespace_id,
        space_id: s.space_id_bytes,
        space_string: format!("u:{byte}"),
        created_at_unix_nanos: at,
        metadata: None,
    });
    record(
        WalPayload::PhaseBody(PhaseBodyRecord::new(
            WalRecordKind::SpaceCreate,
            aid(byte),
            body,
        )),
        at,
    )
}

fn session_create_record(byte: u8, session_id: u64, at: u64) -> WalRecord {
    let s = scope(byte);
    let body = encode_session_create(&SessionCreateBody {
        namespace_id: s.namespace_id,
        space_id: s.space_id_bytes,
        session_id,
        created_at_unix_nanos: at,
        title: None,
    });
    record(
        WalPayload::PhaseBody(PhaseBodyRecord::new(
            WalRecordKind::SessionCreate,
            aid(byte),
            body,
        )),
        at,
    )
}

// ---------------------------------------------------------------------------
// Store-side helpers.
// ---------------------------------------------------------------------------

/// Erase tenant `byte`'s space the way the purge path does: the space key is
/// destroyed before a single row is released.
fn purge_space(meta: &MetadataDb, byte: u8) -> SpacePurgeReport {
    let s = scope(byte);
    let wtxn = meta.write_txn().expect("write txn");
    let report = space_delete_registry(
        &wtxn,
        None,
        meta.space_keys(),
        None,
        s.namespace_id,
        s.space_id_bytes,
        NOW_MS,
    )
    .expect("purge");
    wtxn.commit().expect("commit purge");
    report
}

/// The registry row that proves a space is provisioned, or `None`.
fn space_row_exists(meta: &MetadataDb, byte: u8) -> bool {
    let s = scope(byte);
    let rtxn = meta.read_txn().unwrap();
    space_get(&rtxn, s.namespace_id, s.space_id_bytes)
        .unwrap()
        .is_some()
}

/// The registry row that makes one session addressable, or `None`.
fn session_row_exists(meta: &MetadataDb, byte: u8, session_id: u64) -> bool {
    let s = scope(byte);
    let rtxn = meta.read_txn().unwrap();
    brain_metadata::session_get(&rtxn, s.namespace_id, s.space_id_bytes, session_id)
        .unwrap()
        .is_some()
}

/// The sessions tenant `byte`'s space lists, by id.
fn sessions_listed(meta: &MetadataDb, byte: u8) -> Vec<u64> {
    let s = scope(byte);
    let rtxn = meta.read_txn().unwrap();
    brain_metadata::session_list(&rtxn, s.namespace_id, s.space_id_bytes, 0)
        .unwrap()
        .into_iter()
        .map(|e| e.session_id)
        .collect()
}

fn memory_row_exists(meta: &MetadataDb, slot: u64) -> bool {
    let rtxn = meta.read_txn().unwrap();
    rtxn.open_table(MEMORIES_TABLE)
        .unwrap()
        .get(&mid(slot).to_be_bytes())
        .unwrap()
        .is_some()
}

/// The next LSN the store will hand out. A replay that skips a record still
/// advances this; one that did not would replay the same record on every boot
/// for the life of the shard.
fn store_next_lsn(meta: &MetadataDb) -> u64 {
    let rtxn = meta.read_txn().unwrap();
    rtxn.open_table(NEXT_LSN_TABLE)
        .unwrap()
        .get(&())
        .unwrap()
        .map_or(0, |v| v.value())
}

// ---------------------------------------------------------------------------
// Scenario 1 — ENCODE into a purged space. The subtle one: no SpaceCreate
// anywhere in the log, so nothing names the registry verb that was hardened.
// ---------------------------------------------------------------------------

#[test]
fn an_encode_into_a_space_a_purge_erased_replays_as_a_skip_and_the_boot_completes() {
    let env = Env::new();

    // Submit: one memory for each of two tenants, then a checkpoint, so the
    // prefix is durable and the second boot's skip count is the real one.
    let mut first = vec![
        encode_record(1, SURVIVOR, T0),
        encode_record(2, PURGED, T0 + 1),
    ];
    first.extend(checkpoint_records(5, 2, T0 + 2));
    env.write_wal_records(first);

    let meta = env.open_meta();
    let boot1 = env.boot(&meta).expect("the first boot completes");
    assert_eq!(boot1.records_replayed, 4);
    assert_eq!(boot1.records_skipped, 0);
    assert_eq!(boot1.records_discarded, 0);
    assert_eq!(MetadataSink::durable_lsn(meta.as_ref()), 2);
    assert!(space_row_exists(&meta, PURGED), "the write provisions it");

    // Purge: the tenant erases the space. The key is destroyed first and is
    // never re-minted.
    let report = purge_space(&meta, PURGED);
    assert!(report.existed, "the purge must have had a space to erase");
    let (ns, sp) = key_names(PURGED);
    assert!(!meta.space_keys().holds_space_key(&ns, &sp));
    let (survivor_ns, survivor_sp) = key_names(SURVIVOR);
    assert!(
        meta.space_keys()
            .holds_space_key(&survivor_ns, &survivor_sp),
        "erasing one space must not destroy a sibling's key",
    );

    // Submit again: a write into the now-purged space. The engine refused it
    // and the caller saw it fail, but the WAL journalled the attempt first.
    // The surviving tenant writes after it, so the log goes on past the
    // refusal.
    env.append_wal_records(
        vec![
            encode_record(3, PURGED, T0 + 10),
            encode_record(4, SURVIVOR, T0 + 11),
        ],
        boot1.next_lsn,
        boot1.tail.expect("the first boot recovered a tail"),
    );

    // Recover: the boot that has to complete.
    let boot2 = env
        .boot(&meta)
        .expect("a write into a purged space must not brick the boot");

    assert_eq!(
        boot2.records_replayed, 4,
        "the four records above durable_lsn replay, the refused one among them",
    );
    assert_eq!(
        boot2.records_skipped, 2,
        "only the checkpointed prefix is skipped",
    );
    assert_eq!(
        boot2.records_discarded, 0,
        "discarding is data loss; a refused write is filed, never thrown away",
    );
    assert_eq!(boot2.next_lsn, 7, "the log resumes past every record");

    // The skip advanced the LSN. Without this the same record is replayed on
    // every boot for the life of the shard.
    assert_eq!(
        store_next_lsn(&meta),
        7,
        "the store's next LSN must sit past the refused record at LSN 5",
    );

    // The surviving tenant's rows in the same WAL still applied. This is what
    // makes the skip safe rather than merely quiet.
    assert!(
        memory_row_exists(&meta, 4),
        "a record that followed the refused one must still apply",
    );
    assert!(space_row_exists(&meta, SURVIVOR));
    assert!(
        meta.space_keys()
            .holds_space_key(&survivor_ns, &survivor_sp),
        "the surviving space keeps live key material, so its rows stay readable",
    );

    // The purged space is not re-provisioned: there is no such thing as a
    // space without a key.
    assert!(
        !space_row_exists(&meta, PURGED),
        "replay provisioned a registry row for a space whose key is destroyed",
    );

    // The session the refused ENCODE named is not provisioned either. A
    // session row is addressable on its own key, so one left behind by a
    // write whose space was refused is a session in a space that does not
    // exist.
    assert!(
        !session_row_exists(&meta, PURGED, 42),
        "replay left the refused write's session row addressable in a space \
         whose key is destroyed",
    );
    assert!(
        sessions_listed(&meta, PURGED).is_empty(),
        "the refused write's session must not reappear in its space's session \
         listing",
    );
}

// ---------------------------------------------------------------------------
// Scenario 2 — the registry verbs. A create naming a purged space, replayed
// beside a create naming a space that is fine.
// ---------------------------------------------------------------------------

#[test]
fn registry_creates_naming_a_purged_space_skip_while_a_live_spaces_create_still_provisions() {
    let env = Env::new();

    let mut first = vec![
        encode_record(1, SURVIVOR, T0),
        encode_record(2, PURGED, T0 + 1),
    ];
    first.extend(checkpoint_records(5, 2, T0 + 2));
    env.write_wal_records(first);

    let meta = env.open_meta();
    let boot1 = env.boot(&meta).expect("the first boot completes");
    assert_eq!(boot1.records_replayed, 4);

    assert!(purge_space(&meta, PURGED).existed);

    // Both registry verbs name the purged space; a third create names a space
    // that has never been touched, and it must still be provisioned.
    env.append_wal_records(
        vec![
            space_create_record(PURGED, T0 + 10),
            session_create_record(PURGED, 77, T0 + 11),
            space_create_record(NEWCOMER, T0 + 12),
        ],
        boot1.next_lsn,
        boot1.tail.expect("the first boot recovered a tail"),
    );

    let boot2 = env
        .boot(&meta)
        .expect("a registry create for a purged space must not brick the boot");

    assert_eq!(
        boot2.records_replayed, 5,
        "the five records above durable_lsn replay, the two refused creates among them",
    );
    assert_eq!(
        boot2.records_skipped, 2,
        "only the checkpointed prefix is skipped",
    );
    assert_eq!(
        boot2.records_discarded, 0,
        "discarding is data loss; a refused create is filed, never thrown away",
    );
    assert_eq!(boot2.next_lsn, 8, "the log resumes past every record");
    assert_eq!(
        store_next_lsn(&meta),
        8,
        "the store's next LSN must sit past the refused creates at LSN 5 and 6",
    );

    assert!(
        !space_row_exists(&meta, PURGED),
        "a create for a space whose key is destroyed must provision nothing",
    );
    assert!(
        !session_row_exists(&meta, PURGED, 77),
        "a session create for a space whose key is destroyed must provision \
         nothing: a session is never addressable without its space row",
    );
    assert!(
        sessions_listed(&meta, PURGED).is_empty(),
        "the refused session create must not reappear in its space's session \
         listing",
    );
    assert!(
        brain_metadata::space_list(&meta.read_txn().unwrap(), scope(PURGED).namespace_id, 0)
            .unwrap()
            .is_empty(),
        "a purged space must not reappear in its namespace's space listing",
    );
    assert!(
        space_row_exists(&meta, NEWCOMER),
        "the skip must stay narrow: a create whose key mints still provisions",
    );
    let (newcomer_ns, newcomer_sp) = key_names(NEWCOMER);
    assert!(
        meta.space_keys()
            .holds_space_key(&newcomer_ns, &newcomer_sp),
        "the create that provisioned the newcomer must have minted its key",
    );
}

// ---------------------------------------------------------------------------
// Scenario 3 — the fail-stop half. Everything that is not a destroyed key.
// ---------------------------------------------------------------------------

/// How the fault-injecting key source refuses the one space it is poisoned
/// against. Both are rejections a purge did not cause: the substrate is wrong,
/// and an operator repairs it.
#[derive(Clone, Copy, Debug)]
enum SpaceKeyFault {
    /// No keystore is attached, so no space key can be minted anywhere.
    NoKeyMaterial,
    /// The handle keys a different space than the one the record names.
    WrongScope,
}

/// A key source that mints normally except for one space, which it refuses for
/// a reason a purge did not cause.
///
/// A destroyed space key cannot be made to coexist with these in one keystore:
/// destruction is the keystore's own recorded state, while these two are
/// properties of the handle and of the deployment. Injecting them is the only
/// way to drive a non-whitelisted registry rejection through a real replay.
struct FaultySpaceKeys {
    inner: InMemorySpaceKeys,
    poisoned: (String, String),
    fault: SpaceKeyFault,
}

impl FaultySpaceKeys {
    fn refusing(byte: u8, fault: SpaceKeyFault) -> Self {
        Self {
            inner: InMemorySpaceKeys::new(),
            poisoned: key_names(byte),
            fault,
        }
    }

    fn is_poisoned(&self, namespace: &str, space: &str) -> bool {
        self.poisoned.0 == namespace && self.poisoned.1 == space
    }

    fn refusal(&self, namespace: &str, space: &str) -> SpaceKeyError {
        match self.fault {
            SpaceKeyFault::NoKeyMaterial => SpaceKeyError::NoKeyMaterial,
            SpaceKeyFault::WrongScope => SpaceKeyError::WrongScope {
                held_namespace: namespace.to_string(),
                held_space: "0000000000000000000000000000ffff".to_string(),
                namespace: namespace.to_string(),
                space: space.to_string(),
            },
        }
    }
}

impl SpaceKeys for FaultySpaceKeys {
    fn mint_space_key(&self, namespace: &str, space: &str) -> Result<bool, SpaceKeyError> {
        if self.is_poisoned(namespace, space) {
            return Err(self.refusal(namespace, space));
        }
        self.inner.mint_space_key(namespace, space)
    }

    fn holds_space_key(&self, namespace: &str, space: &str) -> bool {
        !self.is_poisoned(namespace, space) && self.inner.holds_space_key(namespace, space)
    }

    fn space_key_retired(&self, namespace: &str, space: &str) -> Result<bool, SpaceKeyError> {
        if self.is_poisoned(namespace, space) {
            return Err(self.refusal(namespace, space));
        }
        self.inner.space_key_retired(namespace, space)
    }

    fn destroy_space_key(
        &self,
        namespace: &str,
        space: &str,
        now_unix_ms: u64,
    ) -> Result<(), SpaceKeyError> {
        if self.is_poisoned(namespace, space) {
            return Err(self.refusal(namespace, space));
        }
        self.inner.destroy_space_key(namespace, space, now_unix_ms)
    }
}

/// The boot still stops on a registry rejection the classifier does not
/// whitelist, and it stops at the record that caused it.
///
/// Only a destroyed space key is an effect nothing can ever produce again.
/// A deployment with no key material and a handle keying a different space
/// both say the substrate is wrong: coming up on them would rebuild a tenant's
/// rows into a registry that disagrees with the keystore, with no record that
/// anything went wrong.
#[test]
fn a_registry_rejection_that_is_not_a_destroyed_key_still_refuses_the_boot() {
    for fault in [SpaceKeyFault::NoKeyMaterial, SpaceKeyFault::WrongScope] {
        let env = Env::with_space_keys(Arc::new(FaultySpaceKeys::refusing(PURGED, fault)));
        env.write_wal_records(vec![
            encode_record(1, SURVIVOR, T0),
            encode_record(2, PURGED, T0 + 1),
        ]);

        let meta = env.open_meta();
        let err = match env.boot(&meta) {
            Err(e) => e,
            Ok(report) => panic!(
                "{fault:?} is damage an operator repairs, not an impossible effect, \
                 but the boot completed: {report:?}",
            ),
        };

        match err {
            RecoveryError::SinkError { lsn, source } => {
                assert_eq!(lsn, 2, "the boot must stop at the record that caused it");
                assert!(
                    matches!(source, MetadataSinkError::Corruption(ref m) if m.contains("registry touch")),
                    "expected a Corruption naming the registry touch for {fault:?}, got {source:?}",
                );
            }
            other => panic!("expected a sink rejection for {fault:?}, got {other:?}"),
        }

        assert!(
            !space_row_exists(&meta, PURGED),
            "a refused mint must leave no registry row for {fault:?}",
        );
    }
}

/// The same scenario with a destroyed key instead of an injected fault, run
/// through the same fixture, so the two outcomes are compared on one harness.
/// Without this pair the classifier's whole point is untestable: a suite that
/// cannot tell a whitelisted rejection from the others proves nothing about
/// either.
#[test]
fn the_same_encode_completes_the_boot_when_the_refusal_is_a_destroyed_key() {
    let env = Env::new();
    env.write_wal_records(vec![
        encode_record(1, SURVIVOR, T0),
        encode_record(2, PURGED, T0 + 1),
    ]);

    // The purge happens before this store ever replays, so the WAL's ENCODE
    // for the purged space is the first record that names it — no SpaceCreate
    // precedes it anywhere in the log.
    let (ns, sp) = key_names(PURGED);
    env.space_keys
        .destroy_space_key(&ns, &sp, NOW_MS)
        .expect("the purge destroys the space key");

    let meta = env.open_meta();
    let report = env
        .boot(&meta)
        .expect("a destroyed key is a refusal the boot files and moves past");
    assert_eq!(report.records_replayed, 2);
    assert_eq!(report.records_discarded, 0);
    assert_eq!(report.next_lsn, 3);
    assert!(store_next_lsn(&meta) >= 3);

    assert!(
        !space_row_exists(&meta, PURGED),
        "no registry row may be provisioned for a space with no key",
    );
    assert!(
        space_row_exists(&meta, SURVIVOR),
        "the surviving tenant's write in the same WAL still applied",
    );
    assert!(memory_row_exists(&meta, 1));
}

const SCHEMA_NAMESPACE: &str = "acme";

fn schema_source(predicate: &str) -> String {
    format!("namespace {SCHEMA_NAMESPACE}\ndefine predicate {predicate} {{ kind: Fact object: Value<text> }}")
}

fn schema_update_record(blob: Vec<u8>) -> WalRecord {
    let body = encode_schema_update(&SchemaUpdateBody {
        namespace: SCHEMA_NAMESPACE.into(),
        version: 1,
        space: SPACE_BASE,
        blob,
        created_at_unix_nanos: T0,
        replace_all: false,
        drops: Vec::new(),
    });
    record(
        WalPayload::PhaseBody(PhaseBodyRecord::new(
            WalRecordKind::SchemaUpdate,
            aid(SURVIVOR),
            body,
        )),
        T0,
    )
}

#[derive(Clone, Default)]
struct SchemaReplayWarnings(Arc<AtomicUsize>);

impl tracing::Subscriber for SchemaReplayWarnings {
    fn enabled(&self, metadata: &tracing::Metadata<'_>) -> bool {
        metadata.is_event()
            && metadata.target() == "brain_metadata::recovery"
            && *metadata.level() == tracing::Level::WARN
    }

    fn event(&self, event: &tracing::Event<'_>) {
        if self.enabled(event.metadata()) {
            for field in ["lsn", "namespace", "space_id", "version", "refusal"] {
                assert!(event.metadata().fields().field(field).is_some(), "{field}");
            }
            self.0.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id {
        tracing::span::Id::from_u64(1)
    }

    fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}
    fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}
    fn enter(&self, _: &tracing::span::Id) {}
    fn exit(&self, _: &tracing::span::Id) {}
}

#[test]
fn a_schema_update_with_a_refused_predicate_name_skips_and_advances_the_lsn() {
    let env = Env::new();
    let source = schema_source(&"p".repeat(65));
    env.write_wal_records(vec![schema_update_record(source.into_bytes())]);

    let meta = env.open_meta();
    let warnings = SchemaReplayWarnings::default();
    let report = tracing::subscriber::with_default(warnings.clone(), || env.boot(&meta)).unwrap();

    assert_eq!(report.records_replayed, 1);
    assert_eq!(report.next_lsn, 2);
    assert_eq!(store_next_lsn(&meta), 2);
    assert_eq!(warnings.0.load(Ordering::Relaxed), 1);
    assert!(schema_get(
        &meta.read_txn().unwrap(),
        DeclScope::base(SCHEMA_NAMESPACE),
        1
    )
    .unwrap()
    .is_none());
}

#[test]
fn a_committed_schema_update_skips_the_existing_version_on_restart() {
    let env = Env::new();
    let source = schema_source("likes");
    env.write_wal_records(vec![schema_update_record(source.clone().into_bytes())]);

    {
        let meta = env.open_meta();
        let schema = brain_protocol::schema::parse_schema(&source).unwrap();
        let validated = brain_protocol::schema::validate(&schema).unwrap();
        let wtxn = meta.write_txn().unwrap();
        assert_eq!(schema_upload(&wtxn, &validated, SPACE_BASE, T0).unwrap(), 1);
        wtxn.commit().unwrap();
    }

    let meta = env.open_meta();
    let warnings = SchemaReplayWarnings::default();
    let report = tracing::subscriber::with_default(warnings.clone(), || env.boot(&meta)).unwrap();
    assert_eq!(report.records_replayed, 1);
    assert_eq!(store_next_lsn(&meta), 2);
    assert_eq!(warnings.0.load(Ordering::Relaxed), 0);
    let rtxn = meta.read_txn().unwrap();
    let scope = DeclScope::base(SCHEMA_NAMESPACE);
    assert!(schema_get(&rtxn, scope, 1).unwrap().is_some());
    assert!(schema_get(&rtxn, scope, 2).unwrap().is_none());
}

#[test]
fn a_schema_update_with_invalid_utf8_refuses_the_boot() {
    let env = Env::new();
    env.write_wal_records(vec![schema_update_record(vec![0xff])]);

    let meta = env.open_meta();
    let before = store_next_lsn(&meta);
    let err = env
        .boot(&meta)
        .expect_err("invalid UTF-8 is WAL corruption");
    assert!(matches!(
        err,
        RecoveryError::SinkError {
            lsn: 1,
            source: MetadataSinkError::Corruption(ref message),
        } if message.contains("schema blob not UTF-8")
    ));
    assert_eq!(store_next_lsn(&meta), before);
}

// ---------------------------------------------------------------------------
// Routing.
// ---------------------------------------------------------------------------

/// The stores a replay in this file routes through: ONE store, standing in for
/// both the shard store and every tenant these fixtures name.
///
/// Routing is by the namespace a record's own field names, and these fixtures
/// name a different tenant per fixture byte. All of them resolve to the single
/// store under test, because what these scenarios assert is which refusals a
/// boot survives, never which file a row lands in. The file that asserts the
/// separation is `restart_reconstruction.rs`.
///
/// Holds a shared handle rather than opening its own: redb takes an exclusive
/// lock per file, so the router cannot open a store the test already has open.
struct OneStore(Arc<MetadataDb>);

impl OneStore {
    fn of(store: &Arc<MetadataDb>) -> Self {
        Self(Arc::clone(store))
    }
}

impl RecoverySinks for OneStore {
    fn durable_lsn(&self) -> u64 {
        MetadataSink::durable_lsn(self.0.as_ref())
    }

    fn namespace_sink(
        &self,
        _namespace: brain_core::NamespaceId,
    ) -> Result<Arc<dyn MetadataSink>, SinkRouteError> {
        Ok(Arc::clone(&self.0) as Arc<dyn MetadataSink>)
    }

    fn shard_sink(&self) -> Arc<dyn MetadataSink> {
        Arc::clone(&self.0) as Arc<dyn MetadataSink>
    }

    fn phase_body_namespace(
        &self,
        _record: &brain_storage::wal::payload::PhaseBodyRecord,
    ) -> Result<brain_core::NamespaceId, SinkRouteError> {
        // Every namespace resolves to the one store here, so this answer never
        // chooses a file.
        Ok(brain_core::NamespaceId::SYSTEM)
    }
}
