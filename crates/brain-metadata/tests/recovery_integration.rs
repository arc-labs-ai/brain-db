//! Cross-crate recovery integration test.
//!
//! Drives `brain_storage::Wal::append` → "crash" (drop everything) →
//! `brain_storage::recovery::recover(&mut ArenaFile, &Path, [u8;16], &dyn RecoverySinks)`,
//! then asserts the final state in [`brain_metadata::MetadataDb`] matches
//! what we wrote.
//!
//! Replay routes each record to the store that owns its namespace. These
//! scenarios are about WAL mechanics, so they route every namespace to the one
//! store under test — see `OneStore` at the end of this file for why that is
//! sound here and which file asserts the separation instead.
//!
//! 7 scenarios:
//!
//! - A: basic write-and-recover round trip
//! - B: durable_lsn from CheckpointEnd shortens replay
//! - C: TXN_COMMIT records survive, TXN_ABORT records are discarded
//! - D: orphan TXN_BEGIN at the WAL tail discards its buffer
//! - E: recover() is idempotent
//! - F: durable_lsn survives MetadataDb close + reopen via the checkpoints table
//! - G: bounded seeded replay convergence

use std::path::PathBuf;

use brain_core::nodes::{CreatedAt, SourceContext, SourceContextParts};
use brain_core::time::{TimePoint, TimePrecision};
use brain_core::{
    EdgeKind, EdgeOrigin, MemoryId, MemoryKind, RequestId, SessionId, SpaceId, TxnId,
};
use brain_metadata::recovery::memory::{seal_encode_payloads, seal_encode_source_context};
use brain_metadata::tables::checkpoint::{latest as latest_checkpoint, CHECKPOINTS_TABLE};
use brain_metadata::tables::edge::{zero_disambiguator, EdgeKey, EDGES_REVERSE_TABLE, EDGES_TABLE};
use brain_metadata::tables::extraction_queue::EXTRACTION_QUEUE_TABLE;
use brain_metadata::tables::idempotency::IDEMPOTENCY_TABLE;
use brain_metadata::tables::memory::{
    flags, space_timeline_key, MEMORIES_BY_SPACE_TIMELINE_TABLE, MEMORIES_TABLE,
};
use brain_metadata::tables::memory_artifacts::{ArtifactSection, ARTIFACT_SECTIONS_TABLE};
use brain_metadata::tables::next_lsn::NEXT_LSN_TABLE;
use brain_metadata::tables::slot_version::SLOT_VERSIONS_TABLE;
use brain_metadata::tables::text::TEXTS_TABLE;
use brain_metadata::MemoryPayload;
use brain_metadata::MetadataDb;
use brain_protocol::envelope::response::EncodeStageArtifact;
use brain_storage::arena::file::ArenaFile;
use brain_storage::recovery::{recover, MetadataSink, RecoverySinks, SinkRouteError};
use brain_storage::wal::payload::{
    CheckpointBeginPayload, CheckpointEndPayload, EncodePayload, ForgetMode, ForgetPayload,
    ForgetReason, LinkPayload, RelationLinkPayload, RelationSupersedePayload,
    RelationTombstonePayload, SpaceTransactionOperation, SpaceTransactionPayload,
    SpaceTransactionPayloadError, TxnAbortPayload, TxnBeginPayload, TxnCommitPayload, WalPayload,
};
use brain_storage::wal::reader::WalReader;
use brain_storage::wal::record::{Lsn, WalRecord};
use brain_storage::wal::wal::Wal;
use brain_storage::wal::WalConfig;
use redb::{ReadableTable, ReadableTableMetadata};

// ---------------------------------------------------------------------------
// Test environment.
// ---------------------------------------------------------------------------

const SHARD_UUID: [u8; 16] = [0xAB; 16];
const ARENA_CAPACITY_SLOTS: u64 = 64;
const T0: u64 = 1_700_000_000_000_000_000;
/// The creation time an ENCODE record carries. A second before the record
/// reaches the log, because the write stamps the memory and the log stamps
/// the append.
const T_CREATED: u64 = T0 - 1_000_000_000;

struct Env {
    _temp: tempfile::TempDir,
    arena_path: PathBuf,
    wal_dir: PathBuf,
    meta_path: PathBuf,
}

impl Env {
    fn new() -> Self {
        let temp = tempfile::tempdir().unwrap();
        let arena_path = temp.path().join("arena.bin");
        let wal_dir = temp.path().join("wal");
        let meta_path = temp.path().join("metadata.redb");
        Self {
            _temp: temp,
            arena_path,
            wal_dir,
            meta_path,
        }
    }

    /// Write `records` to a fresh WAL in this env, then cleanly shut down.
    /// Hosts the async WAL ops on a per-call Glommio executor.
    fn write_wal_records(&self, records: Vec<WalRecord>) {
        let wal_dir = self.wal_dir.clone();
        glommio::LocalExecutorBuilder::default()
            .name("metadata-test-wal")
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

    /// Write `records` through a WAL whose segments roll every
    /// `max_segment_bytes`, so the directory ends up holding several.
    fn write_wal_records_with_segment_size(
        &self,
        records: Vec<WalRecord>,
        max_segment_bytes: usize,
    ) {
        let wal_dir = self.wal_dir.clone();
        glommio::LocalExecutorBuilder::default()
            .name("metadata-test-segmented-wal")
            .spawn(move || async move {
                let wal = Wal::create_with_config(
                    &wal_dir,
                    SHARD_UUID,
                    WalConfig {
                        max_segment_bytes,
                        max_total_bytes: usize::MAX,
                    },
                )
                .await
                .expect("create wal");
                for r in records {
                    wal.append(r).await.expect("append");
                }
                wal.shutdown().await.expect("shutdown");
            })
            .expect("spawn")
            .join()
            .expect("join");
    }

    /// Open the metadata store with the fixture key source attached.
    ///
    /// Every entity replay needs one: the identity row carries only a
    /// name tag, and the replay re-seals the spelling the WAL body
    /// carried under the writing subject's data key.
    fn open_meta(&self) -> std::sync::Arc<MetadataDb> {
        std::sync::Arc::new(
            brain_metadata::test_support::open_fixture_store(
                &self.meta_path,
                brain_metadata::test_support::FIXTURE_TYPE_NAMESPACE,
            )
            .with_space_keys(std::sync::Arc::new(brain_metadata::InMemorySpaceKeys::new()))
            .with_entity_keys(std::sync::Arc::new(
                brain_metadata::tables::entity_mention::fixture_entity_keys(),
            )),
        )
    }

    fn open_arena(&self) -> ArenaFile {
        ArenaFile::open(&self.arena_path, SHARD_UUID, ARENA_CAPACITY_SLOTS).expect("open arena")
    }
}

// ---------------------------------------------------------------------------
// Record-construction helpers.
// ---------------------------------------------------------------------------

fn record(payload: WalPayload, timestamp_ns: u64) -> WalRecord {
    WalRecord::from_typed(Lsn(0), 0, timestamp_ns, 0, &payload)
}

fn mid(slot: u64, version: u32) -> MemoryId {
    MemoryId::pack(1, slot, version)
}

fn aid(byte: u8) -> SpaceId {
    let mut b = [0u8; 16];
    b[15] = byte;
    b.into()
}

fn rid(byte: u8) -> RequestId {
    let mut b = [0u8; 16];
    b[15] = byte;
    RequestId::from(b)
}

fn tid(byte: u8) -> TxnId {
    let mut b = [0u8; 16];
    b[15] = byte;
    TxnId::from(b)
}

/// The text the fixture seals for byte `byte`. Named because a test that
/// opens a replayed payload has to compare against the plaintext, and the
/// record no longer carries one.
fn fixture_text(byte: u8) -> String {
    format!("text for memory {byte}")
}

/// The embedding the ordinary fixture seals. `VECTOR_DIM`-wide, which is not
/// decoration: replay refuses a record whose declared dimension is not this
/// build's.
fn fixture_vector() -> Vec<f32> {
    vec![0.0f32; brain_core::VECTOR_DIM]
}

/// The scope a record naming tenant `byte` is sealed against.
///
/// The associated data binds the namespace, the space and the row id, so the
/// seal has to be rendered against the scope the record itself names — which
/// is why `encode_payload_owned_by` below re-seals rather than patching the
/// two columns after the fact.
fn record_scope(byte: u8) -> brain_metadata::RowScope {
    brain_metadata::RowScope::new(brain_core::NamespaceId::from(u32::from(byte)), aid(byte))
}

/// One ENCODE record for tenant `byte`, carrying `text` and `vector`
/// **sealed by the fixture**.
///
/// The fixture seals because the encode path seals, before the append: the log
/// sits above the subject key, so a plaintext payload there would outlive the
/// destruction of the key every other copy is protected by. These records
/// name no subject, so both payloads are under the space-level payload key —
/// cover rather than erasure, and the form a delegated, hosted write leaves.
fn encode_payload_with(
    slot: u64,
    byte: u8,
    text: &str,
    vector: &[f32],
    source: Option<&SourceContext>,
) -> EncodePayload {
    let keys = brain_metadata::tables::entity_mention::fixture_entity_keys();
    let scope = record_scope(byte);
    let memory_id = mid(slot, 1);
    let sealed = seal_encode_payloads(Some(&keys), scope, memory_id, None, text, vector)
        .expect("the fixture key source holds the space-level payload key");
    let sealed_source_context =
        seal_encode_source_context(Some(&keys), scope, memory_id, None, source)
            .expect("the fixture key source holds the space-level payload key");
    EncodePayload {
        sealed_source_context,
        memory_id,
        request_id: rid(byte),
        space_id: aid(byte),
        // Derive a distinct, non-system namespace per fixture byte so a
        // recovery scenario can assert the owner namespace survives replay.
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
        request_hash: [byte; 32],
        response_payload: vec![],
        deduplicate: false,
        // No dedup opt-in, so no preimage: the BLAKE3 of the text rides the
        // record only for a write that asked to deduplicate, because replay
        // can no longer compute one from a sealed text.
        content_hash: None,
        created_at_unix_nanos: T_CREATED,
        subject: None,
        tier: brain_core::TrustTier::Observed as u8,
    }
}

fn encode_payload(slot: u64, byte: u8) -> EncodePayload {
    encode_payload_with(slot, byte, &fixture_text(byte), &fixture_vector(), None)
}

/// A memory owned by tenant `owner`, with `byte` still distinguishing the
/// record's request id and fingerprints. Two memories inside one tenant take
/// distinct bytes and the same owner.
///
/// Sealed against the OWNER's scope from the start rather than patched into
/// it: the namespace and the space are in the associated data, so moving those
/// columns under a seal rendered for `byte` would leave a payload that opens
/// under nothing. The request id, the request hash and the model fingerprint
/// are in no binding, so those are the three this overrides.
fn encode_payload_owned_by(slot: u64, byte: u8, owner: u8) -> EncodePayload {
    let mut p = encode_payload_with(slot, owner, &fixture_text(byte), &fixture_vector(), None);
    p.request_id = rid(byte);
    p.request_hash = [byte; 32];
    p.embedding_model_fp = [byte; 16];
    p
}

/// The `(namespace, space)` a mutation names to reach tenant `owner`'s rows.
/// A record carrying any other pair is refused on replay, the same way the
/// write path refused it.
fn owner_scope(owner: u8) -> (brain_core::NamespaceId, SpaceId) {
    (brain_core::NamespaceId::from(u32::from(owner)), aid(owner))
}

const RECORDS_CACHE: std::num::NonZeroUsize = std::num::NonZeroUsize::new(1024 * 1024).unwrap();

fn open_grouped_records(
    root: &std::path::Path,
    namespace: brain_core::NamespaceId,
    space: SpaceId,
) -> (
    MetadataDb,
    brain_metadata::PublishedSpaceRecords,
    brain_metadata::SpacePlacement,
) {
    use brain_crypto::{generate_kek, GenerationKeystore, KeyRing, LogSigner, MemoryReplica};
    use brain_metadata::{
        GenerationKeyState, GenerationRootKeys, PublishedSpaceRecords, SpacePlacements,
        SpaceProvisionOutcome, SpacePublicationContinuation, StagedSpaceRegistration,
    };
    use brain_storage::{NamespaceCatalog, SpaceGenerationPaths};
    use std::{num::NonZeroU64, sync::Arc};

    let catalog =
        NamespaceCatalog::reconcile(root, &[(namespace.raw(), "recovery".into())]).unwrap();
    let paths = catalog.lookup(namespace).unwrap();
    std::fs::create_dir_all(paths.root()).unwrap();
    let control = MetadataDb::open(paths.metadata_db()).unwrap();
    let limit = NonZeroU64::MIN;
    SpacePlacements::new(control.db(), paths.uuid(), limit)
        .unwrap()
        .initialize()
        .unwrap();
    let ring = KeyRing::new(1, generate_kek().unwrap().as_ref()).unwrap();
    let signer = LogSigner::generate().unwrap();
    let mut custody = GenerationKeystore::create(
        &root.join("custody"),
        Arc::new(MemoryReplica::new()),
        signer.verifier(),
    )
    .unwrap();

    let mut publication = SpacePublicationContinuation::new(
        &control,
        &catalog,
        namespace,
        &mut custody,
        &ring,
        RECORDS_CACHE,
        limit,
    )
    .unwrap();
    let registration =
        StagedSpaceRegistration::new(paths.uuid(), space, [4; 16], 19, "recovery".into(), None)
            .unwrap();
    let SpaceProvisionOutcome::Published(receipt) =
        publication.provision_first(registration).unwrap()
    else {
        panic!("SPACE_CREATE must publish the fixture space");
    };
    let active = publication
        .active_after_publication(receipt)
        .unwrap()
        .placement();
    let identity = active.intent().identity();
    let generation = SpaceGenerationPaths::new(root, &paths, identity).unwrap();
    let GenerationKeyState::Live(snapshot) = GenerationRootKeys::new(identity, &mut custody, &ring)
        .unwrap()
        .lookup_existing()
        .unwrap()
    else {
        panic!("published space must have a live generation key");
    };

    let pin = PublishedSpaceRecords::pin(&generation, active, snapshot).unwrap();
    let (db, pin) = pin.open_for_replay(RECORDS_CACHE).unwrap();
    (
        db.with_entity_keys(std::sync::Arc::new(
            brain_metadata::tables::entity_mention::fixture_entity_keys(),
        )),
        pin,
        active,
    )
}

fn lifecycle_encode_record(slot: u64, request: u8, at: u64) -> WalRecord {
    let mut body = encode_payload_owned_by(slot, request, 1);
    body.sealed_vector.clear();
    body.vector_dims = 0;
    record(WalPayload::Encode(body), at)
}

fn forget_group(
    identity: brain_storage::SpaceIdentity,
    at: u64,
    payload: ForgetPayload,
) -> Result<SpaceTransactionPayload, SpaceTransactionPayloadError> {
    let member = SpaceTransactionOperation::forget(payload, [0x90; 32], at)?;
    SpaceTransactionPayload::new_group(
        identity,
        TxnId(uuid::Uuid::from_u128(u128::from(at))),
        at,
        vec![member],
    )
}

fn grouped_record(group: &SpaceTransactionPayload) -> WalRecord {
    WalRecord {
        lsn: Lsn(0),
        kind: brain_storage::wal::WalRecordKind::SpaceTransaction,
        flags: 0,
        timestamp_ns: group.committed_at_unix_nanos(),
        space_id_lo64: group.identity().space().0.as_u128() as u64,
        payload: group.encode_to_bytes(),
    }
}

fn segmented_encode_records() -> Vec<WalRecord> {
    (1..=32u64)
        .map(|slot| {
            record(
                WalPayload::Encode(encode_payload(slot, slot as u8)),
                T0 + slot,
            )
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Scenario A — basic write-and-recover.
// ---------------------------------------------------------------------------

#[test]
fn scenario_a_basic_write_then_recover() {
    let env = Env::new();

    let id1 = mid(1, 1);
    let id2 = mid(2, 1);
    // A third memory inside tenant 1, so the edge joins a pair one tenant
    // owns — an edge across id1 and id2 would span two tenants, which no
    // write could have produced.
    let id3 = mid(3, 1);
    let p1 = encode_payload(1, 1);
    let p2 = encode_payload(2, 2);
    let p3 = encode_payload_owned_by(3, 3, 1);
    let (link_namespace, link_space) = owner_scope(1);

    env.write_wal_records(vec![
        record(WalPayload::Encode(p1.clone()), T0),
        record(WalPayload::Encode(p2.clone()), T0 + 1),
        record(WalPayload::Encode(p3.clone()), T0 + 2),
        record(
            WalPayload::Link(LinkPayload {
                source: brain_core::NodeRef::Memory(id1),
                target: brain_core::NodeRef::Memory(id3),
                edge_kind: brain_core::EdgeKindRef::Builtin(EdgeKind::Caused),
                weight: 0.9,
                origin: EdgeOrigin::Explicit,
                space_id: link_space,
                namespace_id: link_namespace,
            }),
            T0 + 3,
        ),
    ]);

    // Crash + recover.
    let mut arena = env.open_arena();
    let meta = env.open_meta();
    let (report, _allocator) =
        recover(&mut arena, &env.wal_dir, SHARD_UUID, &OneStore::of(&meta)).expect("recover");
    assert_eq!(report.records_replayed, 4);
    assert_eq!(report.records_skipped, 0);
    assert_eq!(report.records_discarded, 0);

    let rtxn = meta.read_txn().unwrap();
    // memories
    let mems = rtxn.open_table(MEMORIES_TABLE).unwrap();
    let m1 = mems
        .get(&id1.to_be_bytes())
        .unwrap()
        .expect("id1 recovered");
    let m2 = mems
        .get(&id2.to_be_bytes())
        .unwrap()
        .expect("id2 recovered");
    // The owning namespace rides the WAL Encode payload, so recovery must
    // rebuild each row under its real tenant (fixture byte N → namespace N),
    // never the SYSTEM fallback — cross-tenant isolation survives a restart.
    assert_eq!(m1.value().namespace().raw(), 1);
    assert_eq!(m2.value().namespace().raw(), 2);
    drop(m1);
    drop(m2);
    // texts
    //
    // The replayed rows name no subject (the fixture payloads carry none), so
    // their text is sealed under the SPACE-level payload key §3c decides for
    // that form — ciphertext, not plaintext, so the assertion is that it
    // opens to the replayed text and not that the stored bytes equal it.
    {
        let texts = rtxn.open_table(TEXTS_TABLE).unwrap();
        assert!(matches!(
            texts.get(&id1.to_be_bytes()).unwrap().unwrap().value(),
            MemoryPayload::Space(_)
        ));
    }
    assert_eq!(
        open_text(&rtxn, &meta, id1).as_deref(),
        Some(fixture_text(1).as_bytes()),
        "a replayed ENCODE's text opens under the key its own row names"
    );
    // edges
    let out = rtxn.open_table(EDGES_TABLE).unwrap();
    assert_eq!(out.iter().unwrap().count(), 1);
    // idempotency
    let idem = rtxn.open_table(IDEMPOTENCY_TABLE).unwrap();
    assert!(idem
        .get(&<[u8; 16]>::from(p1.request_id))
        .unwrap()
        .is_some());
    // slot_versions
    let sv = rtxn.open_table(SLOT_VERSIONS_TABLE).unwrap();
    assert_eq!(sv.get(&1u64).unwrap().unwrap().value(), 1);
    assert_eq!(sv.get(&2u64).unwrap().unwrap().value(), 1);
    assert_eq!(sv.get(&3u64).unwrap().unwrap().value(), 1);
    // next_lsn
    let nl = rtxn.open_table(NEXT_LSN_TABLE).unwrap();
    assert_eq!(nl.get(&()).unwrap().unwrap().value(), 5);
}

#[test]
fn scenario_encode_replay_restores_derived_state() {
    const REPLAY_TEXT: &str = "recovered derived state";

    let env = Env::new();
    let expected_vector: Vec<f32> = (0..brain_core::VECTOR_DIM)
        .map(|i| i as f32 * 0.001)
        .collect();
    let created_at = CreatedAt::new(
        TimePoint::Instant(i128::from(T0 - 7)),
        TimePrecision::Nanos,
        None,
    )
    .unwrap();
    let source = SourceContext::new(
        SourceContextParts {
            created_at: Some(created_at.clone()),
            creator: None,
            submitter: None,
            audience: Vec::new(),
            source: None,
            attachments: Vec::new(),
            lang: None,
            region: None,
            segments: Vec::new(),
        },
        REPLAY_TEXT,
    )
    .unwrap();
    let payload = EncodePayload {
        salience_initial: 0.875,
        kind: MemoryKind::Semantic,
        ..encode_payload_with(7, 7, REPLAY_TEXT, &expected_vector, Some(&source))
    };
    let id = payload.memory_id;

    env.write_wal_records(vec![record(WalPayload::Encode(payload.clone()), T0 + 7)]);
    let mut arena = env.open_arena();
    let meta = env.open_meta();
    let (report, _) = recover(&mut arena, &env.wal_dir, SHARD_UUID, &OneStore::of(&meta)).unwrap();
    assert_eq!(report.records_replayed, 1);

    let first_state = {
        let rtxn = meta.read_txn().unwrap();
        let memories = rtxn.open_table(MEMORIES_TABLE).unwrap();
        let mem = memories.get(&id.to_be_bytes()).unwrap().unwrap();
        let mem = mem.value();
        assert_eq!(mem.ingested_at, T_CREATED);
        assert_eq!(
            mem.open_source_context(meta.subject_keys(), REPLAY_TEXT)
                .unwrap()
                .as_ref(),
            Some(&source)
        );
        let timeline_key = space_timeline_key(
            mem.namespace_id,
            mem.space_id_bytes,
            mem.ingested_at,
            mem.session_id,
            mem.memory_id_bytes,
        );

        let vector_bytes = open_vector(&rtxn, &meta, id).expect("recovered vector");
        let decoded_vector: Vec<f32> = vector_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| f32::from_le_bytes(*chunk))
            .collect();
        assert_eq!(decoded_vector, expected_vector);

        let timeline = rtxn.open_table(MEMORIES_BY_SPACE_TIMELINE_TABLE).unwrap();
        assert!(timeline.get(timeline_key.as_slice()).unwrap().is_some());

        let queue = rtxn.open_table(EXTRACTION_QUEUE_TABLE).unwrap();
        assert_eq!(
            queue.get(&id.to_be_bytes()).unwrap().unwrap().value(),
            T0 + 7
        );

        {
            let artifacts = rtxn.open_table(ARTIFACT_SECTIONS_TABLE).unwrap();
            assert!(matches!(
                artifacts
                    .get(ArtifactSection::Record.key(id))
                    .unwrap()
                    .expect("recovered artifact")
                    .value(),
                MemoryPayload::Space(_)
            ));
        }
        let artifact_json = open_bundle(&rtxn, &meta, id).expect("recovered artifact");
        let artifact: EncodeStageArtifact = serde_json::from_slice(&artifact_json).unwrap();
        let record = artifact.record.expect("recovered artifact record");
        // The bundle states the PLAINTEXT length and the PLAINTEXT dimension,
        // and the record carries both as scalars beside the ciphertext for
        // exactly this reason: replay cannot measure a payload it cannot open.
        // So these compare against the plaintext the fixture sealed, which is
        // the only thing that can catch a record that stated the ciphertext's
        // size instead.
        assert_eq!(record.text_len, REPLAY_TEXT.len() as u32);
        assert_eq!(record.vector_dim, expected_vector.len() as u32);
        assert_eq!(record.kind, 1);
        assert_eq!(record.salience, payload.salience_initial);
        assert_eq!(record.ingested_at, T_CREATED);
        assert_eq!(record.created_at, Some((&created_at).into()));

        // The stored ciphertext of the two COPIED classes, straight off their
        // tables with no key in the picture. Captured so the second replay can
        // be held to the stronger claim below.
        let stored_text = rtxn
            .open_table(TEXTS_TABLE)
            .unwrap()
            .get(&id.to_be_bytes())
            .unwrap()
            .expect("a text row")
            .value();
        let stored_vector = brain_metadata::memory_vector_pointer_get(&rtxn, id).unwrap();

        (
            stored_text,
            stored_vector,
            vector_bytes,
            timeline_key,
            artifact_json,
        )
    };

    let (report, _) = recover(&mut arena, &env.wal_dir, SHARD_UUID, &OneStore::of(&meta)).unwrap();
    assert_eq!(report.records_replayed, 1);
    let second_state = {
        let rtxn = meta.read_txn().unwrap();
        let vector_bytes = open_vector(&rtxn, &meta, id).expect("vector after replay");
        let timeline = rtxn.open_table(MEMORIES_BY_SPACE_TIMELINE_TABLE).unwrap();
        let memories = rtxn.open_table(MEMORIES_TABLE).unwrap();
        let mem = memories.get(&id.to_be_bytes()).unwrap().unwrap();
        let mem = mem.value();
        assert_eq!(
            mem.sealed_source_context(),
            payload.sealed_source_context.as_slice()
        );
        let timeline_key = space_timeline_key(
            mem.namespace_id,
            mem.space_id_bytes,
            mem.ingested_at,
            mem.session_id,
            mem.memory_id_bytes,
        );
        assert!(timeline.get(timeline_key.as_slice()).unwrap().is_some());
        // Two replays of one record produce the same state, and the
        // comparison is STRONGER than it was. The text and the embedding are
        // copied out of the record, so their stored CIPHERTEXT is
        // byte-identical across replays — which a re-sealing replay could not
        // satisfy, because every seal draws a fresh nonce. That inequality is
        // what this assertion now rules out.
        //
        // The write-artifact bundle is the one class replay produces rather
        // than copies, so it IS re-sealed and its ciphertext is free to
        // differ; only its plaintext is compared, through `open_bundle`.
        let stored_text = rtxn
            .open_table(TEXTS_TABLE)
            .unwrap()
            .get(&id.to_be_bytes())
            .unwrap()
            .expect("a text row after replay")
            .value();
        let stored_vector = brain_metadata::memory_vector_pointer_get(&rtxn, id).unwrap();
        let artifact_json = open_bundle(&rtxn, &meta, id).expect("artifact after replay");
        (
            stored_text,
            stored_vector,
            vector_bytes,
            timeline_key,
            artifact_json,
        )
    };
    assert_eq!(second_state, first_state);
}

// ---------------------------------------------------------------------------
// Scenario A2 — a boot over cross-tenant mutation records.
//
// The group constructor refuses a foreign memory ID. Namespace LINK replay
// still accounts for a refused unlink and preserves the original edge.
// ---------------------------------------------------------------------------

#[test]
fn scenario_a2_cross_tenant_mutations_leave_the_owners_rows_and_the_boot_completes() {
    let env = Env::new();

    // Tenant 1 owns two memories; tenant 1 links them and forgets one.
    let owned = mid(1, 1);
    let sibling = mid(2, 1);
    let (owner_namespace, owner_space) = owner_scope(1);
    let (intruder_namespace, _) = owner_scope(7);

    let owner_identity = brain_storage::SpaceIdentity::new(
        brain_storage::NamespaceUuid::from_bytes([1; 16]),
        owner_space,
        uuid::Uuid::from_bytes([2; 16]),
    )
    .unwrap();
    let cross_namespace = forget_group(
        owner_identity,
        T0 + 3,
        ForgetPayload {
            memory_id: owned,
            request_id: rid(0x90),
            space_id: owner_space,
            namespace_id: intruder_namespace,
            mode: ForgetMode::Hard,
            reason: ForgetReason::ClientRequest,
        },
    );
    assert!(matches!(
        cross_namespace,
        Err(SpaceTransactionPayloadError::Invalid(
            "FORGET memory belongs to another namespace"
        ))
    ));

    env.write_wal_records(vec![
        record(WalPayload::Encode(encode_payload_owned_by(1, 1, 1)), T0),
        record(WalPayload::Encode(encode_payload_owned_by(2, 2, 1)), T0 + 1),
        // Tenant 1 joins its own pair.
        record(
            WalPayload::Link(LinkPayload {
                source: brain_core::NodeRef::Memory(owned),
                target: brain_core::NodeRef::Memory(sibling),
                edge_kind: brain_core::EdgeKindRef::Builtin(EdgeKind::Caused),
                weight: 0.9,
                origin: EdgeOrigin::Explicit,
                space_id: owner_space,
                namespace_id: owner_namespace,
            }),
            T0 + 2,
        ),
        record(
            WalPayload::Unlink(brain_storage::wal::payload::UnlinkPayload {
                source: brain_core::NodeRef::Memory(owned),
                target: brain_core::NodeRef::Memory(sibling),
                edge_kind: brain_core::EdgeKindRef::Builtin(EdgeKind::Caused),
                edge_seq: 0,
                space_id: owner_space,
                namespace_id: intruder_namespace,
            }),
            T0 + 4,
        ),
    ]);

    let mut arena = env.open_arena();
    let meta = env.open_meta();
    let (report, _allocator) = recover(&mut arena, &env.wal_dir, SHARD_UUID, &OneStore::of(&meta))
        .expect("a cross-tenant record must not fail the boot");
    assert_eq!(report.records_replayed, 4);
    assert_eq!(
        report.records_discarded, 0,
        "a refused record is a skip, not corruption",
    );

    let rtxn = meta.read_txn().unwrap();
    let mems = rtxn.open_table(MEMORIES_TABLE).unwrap();
    let row = mems
        .get(&owned.to_be_bytes())
        .unwrap()
        .expect("the owner's row survives")
        .value();
    assert_ne!(
        row.flags & flags::ACTIVE,
        0,
        "another namespace's forget must not retire the owner's memory",
    );
    assert_eq!(row.flags & flags::HARD_FORGOTTEN, 0);
    assert_eq!(row.tombstoned_at_unix_nanos, None);
    assert!(
        rtxn.open_table(TEXTS_TABLE)
            .unwrap()
            .get(&owned.to_be_bytes())
            .unwrap()
            .is_some(),
        "a refused hard forget removes no payload row",
    );
    assert_eq!(
        rtxn.open_table(EDGES_TABLE)
            .unwrap()
            .iter()
            .unwrap()
            .count(),
        1,
        "another namespace's unlink must not separate the owner's pair",
    );
}

#[test]
fn replay_link_requires_live_endpoints_and_valid_weight() {
    let env = Env::new();
    let source = mid(1, 1);
    let live_target = mid(2, 1);
    let forgotten_target = mid(3, 1);
    let (namespace_id, space_id) = owner_scope(1);
    let (meta, pin, placement) =
        open_grouped_records(env.meta_path.parent().unwrap(), namespace_id, space_id);
    let meta = std::sync::Arc::new(meta);
    let link = |target, kind, weight| {
        WalPayload::Link(LinkPayload {
            source: brain_core::NodeRef::Memory(source),
            target: brain_core::NodeRef::Memory(target),
            edge_kind: brain_core::EdgeKindRef::Builtin(kind),
            weight,
            origin: EdgeOrigin::Explicit,
            space_id,
            namespace_id,
        })
    };
    env.write_wal_records(vec![
        lifecycle_encode_record(1, 1, T0),
        lifecycle_encode_record(2, 2, T0 + 1),
        lifecycle_encode_record(3, 3, T0 + 2),
        record(link(live_target, EdgeKind::Caused, 0.9), T0 + 3),
        grouped_record(
            &forget_group(
                pin.identity(),
                T0 + 4,
                ForgetPayload {
                    memory_id: forgotten_target,
                    request_id: rid(0x90),
                    space_id,
                    namespace_id,
                    mode: ForgetMode::Soft,
                    reason: ForgetReason::ClientRequest,
                },
            )
            .unwrap(),
        ),
        record(link(live_target, EdgeKind::FollowedBy, 1.5), T0 + 5),
        record(link(forgotten_target, EdgeKind::Caused, 0.9), T0 + 6),
    ]);

    let mut arena = env.open_arena();
    let store = OneStore::grouped(&meta, &pin, placement);
    let (report, _) = recover(&mut arena, &env.wal_dir, SHARD_UUID, &store)
        .expect("refused links must not fail recovery");
    assert_eq!(report.records_replayed, 7);
    assert_eq!(report.records_discarded, 0);

    let rtxn = meta.read_txn().unwrap();
    let memories = rtxn.open_table(MEMORIES_TABLE).unwrap();
    assert!(memories
        .get(forgotten_target.to_be_bytes())
        .unwrap()
        .unwrap()
        .value()
        .is_tombstoned());
    let valid = EdgeKey {
        from: brain_core::NodeRef::Memory(source),
        kind: brain_core::EdgeKindRef::Builtin(EdgeKind::Caused),
        to: brain_core::NodeRef::Memory(live_target),
        disambiguator: zero_disambiguator(),
    };
    for (table, key) in [
        (EDGES_TABLE, valid.encode()),
        (
            EDGES_REVERSE_TABLE,
            EdgeKey {
                from: valid.to,
                to: valid.from,
                ..valid
            }
            .encode(),
        ),
    ] {
        let rows = rtxn.open_table(table).unwrap();
        assert_eq!(rows.len().unwrap(), 1);
        assert_eq!(
            rows.get(key.as_slice()).unwrap().unwrap().value().weight,
            0.9
        );
    }
    let next_lsn = rtxn.open_table(NEXT_LSN_TABLE).unwrap();
    assert_eq!(next_lsn.get(&()).unwrap().unwrap().value(), 8);
}

// ---------------------------------------------------------------------------
// Scenario B — durable_lsn from CheckpointEnd shortens replay.
// ---------------------------------------------------------------------------

#[test]
fn scenario_b_checkpoint_shortens_replay() {
    let env = Env::new();

    env.write_wal_records(vec![
        record(WalPayload::Encode(encode_payload(1, 1)), T0),
        record(WalPayload::Encode(encode_payload(2, 2)), T0 + 1),
        record(
            WalPayload::CheckpointBegin(CheckpointBeginPayload {
                checkpoint_id: 1,
                started_at_unix_nanos: T0 + 2,
            }),
            T0 + 2,
        ),
        record(
            WalPayload::CheckpointEnd(CheckpointEndPayload {
                checkpoint_id: 1,
                durable_lsn: 2,
                arena_capacity: 1024,
            }),
            T0 + 3,
        ),
        record(WalPayload::Encode(encode_payload(3, 3)), T0 + 4),
        record(WalPayload::Encode(encode_payload(4, 4)), T0 + 5),
    ]);

    // First recover: durable_lsn=0, all 6 records applied. The checkpoint
    // covers the two encodes appended before its BEGIN record.
    {
        let mut arena = env.open_arena();
        let meta = env.open_meta();
        let (report, _) =
            recover(&mut arena, &env.wal_dir, SHARD_UUID, &OneStore::of(&meta)).unwrap();
        assert_eq!(report.records_replayed, 6);
        assert_eq!(report.records_skipped, 0);
        assert_eq!(meta.durable_lsn(), 2);
    }

    // Close + reopen MetadataDb. durable_lsn must persist via the
    // checkpoints table.
    {
        let meta = env.open_meta();
        assert_eq!(
            meta.durable_lsn(),
            2,
            "durable_lsn must survive close + reopen"
        );
    }

    // Second recover with the seeded durable_lsn: records 1..=2 are
    // skipped, the checkpoint records and both later encodes replay.
    {
        let mut arena = env.open_arena();
        let meta = env.open_meta();
        let (report, _) =
            recover(&mut arena, &env.wal_dir, SHARD_UUID, &OneStore::of(&meta)).unwrap();
        assert_eq!(report.records_skipped, 2);
        assert_eq!(report.records_replayed, 4);
    }
}

// ---------------------------------------------------------------------------
// Scenario C — committed vs aborted transactions.
// ---------------------------------------------------------------------------

#[test]
fn scenario_c_txn_commit_vs_abort() {
    let env = Env::new();

    let id_outside = mid(1, 1);
    let id_committed_a = mid(2, 1);
    let id_committed_b = mid(3, 1);
    let id_aborted = mid(4, 1);

    let p_outside = encode_payload(1, 10);
    let mut p_committed_a = encode_payload(2, 20);
    p_committed_a.memory_id = id_committed_a;
    let mut p_committed_b = encode_payload(3, 21);
    p_committed_b.memory_id = id_committed_b;
    let mut p_aborted = encode_payload(4, 30);
    p_aborted.memory_id = id_aborted;

    let txn_a = tid(1);
    let txn_b = tid(2);

    env.write_wal_records(vec![
        record(WalPayload::Encode(p_outside.clone()), T0),
        // Committed bracket.
        record(
            WalPayload::TxnBegin(TxnBeginPayload {
                txn_id: txn_a,
                expected_record_count: 2,
            }),
            T0 + 1,
        ),
        record(WalPayload::Encode(p_committed_a.clone()), T0 + 2),
        record(WalPayload::Encode(p_committed_b.clone()), T0 + 3),
        record(
            WalPayload::TxnCommit(TxnCommitPayload { txn_id: txn_a }),
            T0 + 4,
        ),
        // Aborted bracket.
        record(
            WalPayload::TxnBegin(TxnBeginPayload {
                txn_id: txn_b,
                expected_record_count: 1,
            }),
            T0 + 5,
        ),
        record(WalPayload::Encode(p_aborted.clone()), T0 + 6),
        record(
            WalPayload::TxnAbort(TxnAbortPayload {
                txn_id: txn_b,
                reason_code: 0,
            }),
            T0 + 7,
        ),
    ]);

    let mut arena = env.open_arena();
    let meta = env.open_meta();
    let (report, _) = recover(&mut arena, &env.wal_dir, SHARD_UUID, &OneStore::of(&meta)).unwrap();
    // 1 outside + 4 committed (begin+2 encodes+commit) = 5 replayed.
    // 2 inside aborted bracket (begin + encode) discarded.
    assert_eq!(report.records_replayed, 5);
    assert_eq!(report.records_discarded, 2);

    let rtxn = meta.read_txn().unwrap();
    let mems = rtxn.open_table(MEMORIES_TABLE).unwrap();
    assert!(mems.get(&id_outside.to_be_bytes()).unwrap().is_some());
    assert!(mems.get(&id_committed_a.to_be_bytes()).unwrap().is_some());
    assert!(mems.get(&id_committed_b.to_be_bytes()).unwrap().is_some());
    assert!(
        mems.get(&id_aborted.to_be_bytes()).unwrap().is_none(),
        "aborted transaction's record must not be applied"
    );
}

// ---------------------------------------------------------------------------
// Scenario D — orphan TxnBegin at the WAL tail.
// ---------------------------------------------------------------------------

#[test]
fn scenario_d_orphan_txn_at_tail() {
    let env = Env::new();
    let id_inside = mid(7, 1);
    let mut p_inside = encode_payload(7, 7);
    p_inside.memory_id = id_inside;

    // No commit / abort — simulates a crash mid-txn.
    env.write_wal_records(vec![
        record(
            WalPayload::TxnBegin(TxnBeginPayload {
                txn_id: tid(9),
                expected_record_count: 1,
            }),
            T0,
        ),
        record(WalPayload::Encode(p_inside.clone()), T0 + 1),
    ]);

    let mut arena = env.open_arena();
    let meta = env.open_meta();
    let (report, _) = recover(&mut arena, &env.wal_dir, SHARD_UUID, &OneStore::of(&meta)).unwrap();
    // The 2 orphan records (begin + encode) are discarded.
    assert_eq!(report.records_discarded, 2);
    assert_eq!(report.records_replayed, 0);

    let rtxn = meta.read_txn().unwrap();
    let mems_open = rtxn.open_table(MEMORIES_TABLE);
    match mems_open {
        Ok(t) => assert!(t.get(&id_inside.to_be_bytes()).unwrap().is_none()),
        Err(redb::TableError::TableDoesNotExist(_)) => {
            // No records made it into the metadata at all.
        }
        Err(e) => panic!("unexpected: {e:?}"),
    }
}

// ---------------------------------------------------------------------------
// Scenario E — recover() is idempotent.
// ---------------------------------------------------------------------------

#[test]
fn scenario_e_recover_is_idempotent() {
    let env = Env::new();

    env.write_wal_records(
        (1..=3u64)
            .map(|i| record(WalPayload::Encode(encode_payload(i, i as u8)), T0 + i))
            .collect(),
    );

    let mut arena = env.open_arena();
    let meta = env.open_meta();

    let (report1, _) = recover(&mut arena, &env.wal_dir, SHARD_UUID, &OneStore::of(&meta)).unwrap();
    assert_eq!(report1.records_replayed, 3);

    let row_count_after_first = {
        let rtxn = meta.read_txn().unwrap();
        rtxn.open_table(MEMORIES_TABLE)
            .unwrap()
            .iter()
            .unwrap()
            .count()
    };

    // Second recover on the same in-memory state. Records aren't
    // skipped on a fresh sink, but redb's `insert` overwrites — so the
    // table state is unchanged.
    let (report2, _) = recover(&mut arena, &env.wal_dir, SHARD_UUID, &OneStore::of(&meta)).unwrap();
    // The sink's durable_lsn doesn't advance on Encode (only on
    // CheckpointEnd), so records aren't skipped; they re-apply.
    assert_eq!(report2.records_replayed, 3);
    let row_count_after_second = {
        let rtxn = meta.read_txn().unwrap();
        rtxn.open_table(MEMORIES_TABLE)
            .unwrap()
            .iter()
            .unwrap()
            .count()
    };
    assert_eq!(
        row_count_after_first, row_count_after_second,
        "second recover must not duplicate rows"
    );
}

// ---------------------------------------------------------------------------
// Scenario F — durable_lsn survives MetadataDb close + reopen.
// ---------------------------------------------------------------------------

#[test]
fn scenario_f_durable_lsn_survives_reopen() {
    let env = Env::new();

    env.write_wal_records(vec![
        record(
            WalPayload::CheckpointBegin(CheckpointBeginPayload {
                checkpoint_id: 5,
                started_at_unix_nanos: T0,
            }),
            T0,
        ),
        record(
            WalPayload::CheckpointEnd(CheckpointEndPayload {
                checkpoint_id: 5,
                durable_lsn: 1,
                arena_capacity: 1024,
            }),
            T0 + 1,
        ),
    ]);

    {
        let mut arena = env.open_arena();
        let meta = env.open_meta();
        recover(&mut arena, &env.wal_dir, SHARD_UUID, &OneStore::of(&meta)).unwrap();
        assert_eq!(meta.durable_lsn(), 1);
    }

    // Reopen and re-read.
    let meta = env.open_meta();
    assert_eq!(meta.durable_lsn(), 1);

    // The checkpoint row itself is still there with the right fields.
    let rtxn = meta.read_txn().unwrap();
    let t = rtxn.open_table(CHECKPOINTS_TABLE).unwrap();
    let latest = latest_checkpoint(&t).unwrap().unwrap();
    assert_eq!(latest.checkpoint_id, 5);
    assert_eq!(latest.durable_lsn, 1);
    assert_eq!(latest.started_at_unix_nanos, T0);
    assert_eq!(latest.completed_at_unix_nanos, T0 + 1);
}

// ---------------------------------------------------------------------------
// Scenario G — 100-iteration seeded loop (phase exit criterion).
// ---------------------------------------------------------------------------

/// Simple deterministic xorshift64* PRNG. Avoids pulling in `rand` for one
/// looped test; we don't need cryptographic randomness, just reproducible
/// pseudo-randomness.
struct Xs(u64);
impl Xs {
    fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn range(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

#[test]
fn scenario_g_seeded_loop_converges() {
    for seed in 0u64..2 {
        run_iteration(seed);
    }
}

fn run_iteration(seed: u64) {
    let env = Env::new();
    let mut rng = Xs::new(seed.wrapping_add(0xDEAD_BEEF));

    // At most twelve encoded memories per seed.
    let n_records = 5 + rng.range(8);

    // Pre-decide encode slots so we can verify them post-recovery.
    let mut encoded_slots = vec![1];
    let mut next_slot = 2;
    let mut forgotten = None;

    // Pre-build the full ops sequence with the RNG, so we can move it into
    // the Glommio executor (records computed up-front; the executor just
    // appends them in order).
    enum Op {
        Encode(u64),
        Link(u64, u64),
        Forget(u64),
        Checkpoint(u64),
    }
    let mut ops: Vec<(u64, Op)> = Vec::with_capacity(n_records as usize);
    ops.push((T0, Op::Encode(1)));
    for i in 1..n_records {
        let ts = T0 + i;
        let pick = rng.range(10);
        match pick {
            0..=5 => {
                let slot = next_slot;
                next_slot += 1;
                encoded_slots.push(slot);
                ops.push((ts, Op::Encode(slot)));
            }
            6..=7 => {
                if encoded_slots.len() >= 2 {
                    let a = encoded_slots[(rng.range(encoded_slots.len() as u64)) as usize];
                    let b = encoded_slots[(rng.range(encoded_slots.len() as u64)) as usize];
                    if a != b {
                        ops.push((ts, Op::Link(a, b)));
                    }
                }
            }
            8 => {
                if let Some(&slot) = encoded_slots.first() {
                    forgotten = Some(slot);
                    ops.push((ts, Op::Forget(slot)));
                }
            }
            _ => {
                ops.push((ts, Op::Checkpoint(i + 1)));
            }
        }
    }

    let forgotten_slot = forgotten.unwrap_or_else(|| {
        let slot = encoded_slots[0];
        ops.push((T0 + n_records + 1, Op::Forget(slot)));
        slot
    });

    let wal_dir = env.wal_dir.clone();
    let seed_byte = seed as u8;
    // One tenant owns every memory in an iteration, so a link joins a pair
    // that tenant owns and its forget names its own row.
    let owner = 1u8;
    let (owner_namespace, owner_space) = owner_scope(owner);
    let (meta, pin, placement) = open_grouped_records(
        env.meta_path.parent().unwrap(),
        owner_namespace,
        owner_space,
    );
    let meta = std::sync::Arc::new(meta);
    let identity = pin.identity();
    glommio::LocalExecutorBuilder::default()
        .name("scenario-g-wal")
        .spawn(move || async move {
            let wal = Wal::create(&wal_dir, SHARD_UUID).await.expect("create");
            for (ts, op) in ops {
                match op {
                    Op::Encode(slot) => {
                        wal.append(lifecycle_encode_record(slot, slot as u8 ^ seed_byte, ts))
                            .await
                            .unwrap();
                    }
                    Op::Link(a, b) => {
                        wal.append(record(
                            WalPayload::Link(LinkPayload {
                                source: brain_core::NodeRef::Memory(mid(a, 1)),
                                target: brain_core::NodeRef::Memory(mid(b, 1)),
                                edge_kind: brain_core::EdgeKindRef::Builtin(EdgeKind::Caused),
                                weight: 0.5,
                                origin: EdgeOrigin::Explicit,
                                space_id: owner_space,
                                namespace_id: owner_namespace,
                            }),
                            ts,
                        ))
                        .await
                        .unwrap();
                    }
                    Op::Forget(slot) => {
                        wal.append(grouped_record(
                            &forget_group(
                                identity,
                                ts,
                                ForgetPayload {
                                    memory_id: mid(slot, 1),
                                    request_id: RequestId::from(u128::from(ts).to_be_bytes()),
                                    space_id: owner_space,
                                    namespace_id: owner_namespace,
                                    mode: ForgetMode::Soft,
                                    reason: ForgetReason::ClientRequest,
                                },
                            )
                            .unwrap(),
                        ))
                        .await
                        .unwrap();
                    }
                    Op::Checkpoint(cid) => {
                        wal.append(record(
                            WalPayload::CheckpointBegin(CheckpointBeginPayload {
                                checkpoint_id: cid,
                                started_at_unix_nanos: ts,
                            }),
                            ts,
                        ))
                        .await
                        .unwrap();
                        let durable_lsn = wal.next_lsn().saturating_sub(1);
                        wal.append(record(
                            WalPayload::CheckpointEnd(CheckpointEndPayload {
                                checkpoint_id: cid,
                                durable_lsn,
                                arena_capacity: 1024,
                            }),
                            ts + 1,
                        ))
                        .await
                        .unwrap();
                    }
                }
            }
            wal.shutdown().await.unwrap();
        })
        .expect("spawn")
        .join()
        .expect("join");

    // Recover.
    {
        let mut arena = env.open_arena();
        let store = OneStore::grouped(&meta, &pin, placement);
        recover(&mut arena, &env.wal_dir, SHARD_UUID, &store)
            .unwrap_or_else(|e| panic!("recover seed={seed}: {e}"));

        // Invariant 1: every encoded memory's row exists (forget
        // doesn't delete the row, only sets the flag).
        let rtxn = meta.read_txn().unwrap();
        let mems = rtxn.open_table(MEMORIES_TABLE).unwrap();
        for slot in &encoded_slots {
            let key = mid(*slot, 1).to_be_bytes();
            assert!(
                mems.get(&key).unwrap().is_some(),
                "seed={seed}: missing memory for slot {slot}"
            );
        }

        // Invariant 2: next_lsn is consistent with the records seen.
        let n = rtxn.open_table(NEXT_LSN_TABLE).unwrap();
        let nl = n.get(&()).unwrap().map(|a| a.value()).unwrap_or(0);
        assert!(
            nl > 0,
            "seed={seed}: next_lsn should be > 0 after non-trivial recovery"
        );
    }

    // Invariant 3: re-recovery is idempotent — row count unchanged.
    let row_count_first = {
        let rtxn = meta.read_txn().unwrap();
        rtxn.open_table(MEMORIES_TABLE)
            .map(|t| t.iter().unwrap().count())
            .unwrap_or(0)
    };
    {
        drop(meta);
        let (meta, pin) = pin.open_for_replay(RECORDS_CACHE).unwrap();
        let meta = std::sync::Arc::new(meta.with_entity_keys(std::sync::Arc::new(
            brain_metadata::tables::entity_mention::fixture_entity_keys(),
        )));
        let mut arena = env.open_arena();
        let store = OneStore::grouped(&meta, &pin, placement);
        recover(&mut arena, &env.wal_dir, SHARD_UUID, &store).unwrap();
        let rtxn = meta.read_txn().unwrap();
        let row_count_second = rtxn
            .open_table(MEMORIES_TABLE)
            .map(|t| t.iter().unwrap().count())
            .unwrap_or(0);
        assert_eq!(
            row_count_first, row_count_second,
            "seed={seed}: re-recovery changed row count"
        );
        let memories = rtxn.open_table(MEMORIES_TABLE).unwrap();
        let row = memories
            .get(mid(forgotten_slot, 1).to_be_bytes())
            .unwrap()
            .unwrap()
            .value();
        assert!(
            !row.is_active(),
            "seed={seed}: forget must survive recovery"
        );
        assert_eq!(row.flags & flags::HARD_FORGOTTEN, 0);
    }
}

// ---------------------------------------------------------------------------
// Scenario H — typed-relation create / supersede / tombstone replay.
//
// Exercises the unified-edge recovery dispatch. Old data dirs
// can't open under the v2 schema, so this scenario writes a WAL with
// three first-class relation records and verifies the rebuilt edge
// rows + sidecar metadata match the live writer's projections.
// ---------------------------------------------------------------------------

fn relid(byte: u8) -> brain_core::RelationId {
    let mut b = [0u8; 16];
    b[0] = 0xA0;
    b[15] = byte;
    brain_core::RelationId::from(b)
}

fn ent(byte: u8) -> brain_core::EntityId {
    let mut b = [0u8; 16];
    b[15] = byte;
    brain_core::EntityId::from(b)
}

/// Register the endpoint entity rows and the relation type a `RelationLink`
/// replay reads out of the store, then return the interned type id. A
/// relation create replays only against a store that already holds both.
fn seed_relation_prereqs(meta: &MetadataDb, endpoints: &[u8]) -> brain_core::RelationTypeId {
    use brain_core::{Cardinality, Entity, EntityType};
    use brain_metadata::entity::ops::{entity_put_named, normalize_name};
    use brain_metadata::relation::types::relation_type_intern;
    use brain_metadata::{DeclScope, RowScope};

    let scope = RowScope::from_bytes(9, <[u8; 16]>::from(aid(1)));
    let wtxn = meta.write_txn().unwrap();
    for byte in endpoints {
        let name = format!("endpoint-{byte}");
        let entity = Entity::new_active(
            ent(*byte),
            EntityType::PERSON_ID,
            name.clone(),
            normalize_name(&name),
            T0,
        );
        entity_put_named(
            &wtxn,
            &brain_metadata::tables::entity_mention::fixture_entity_keys(),
            scope,
            &entity,
            Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT),
            SessionId::DEFAULT,
            brain_core::MemoryId::from_raw(1),
            T0,
        )
        .unwrap();
    }
    let ty = relation_type_intern(
        &wtxn,
        DeclScope::base("recovery"),
        "knows",
        None,
        None,
        Cardinality::ManyToMany,
        false,
        1,
        "",
        T0,
    )
    .unwrap();
    wtxn.commit().unwrap();
    ty
}

fn relation_link_payload(
    rid_byte: u8,
    from: u8,
    to: u8,
    supersedes: Option<brain_core::RelationId>,
    chain_root: brain_core::RelationId,
    evidence: Vec<MemoryId>,
    relation_type: brain_core::RelationTypeId,
) -> RelationLinkPayload {
    RelationLinkPayload {
        relation_id: relid(rid_byte),
        from: brain_core::NodeRef::Entity(ent(from)),
        to: brain_core::NodeRef::Entity(ent(to)),
        relation_type_id: relation_type,
        chain_root,
        confidence: 0.88,
        polarity: brain_core::nodes::assertion::Polarity::Affirmed,
        modality: brain_core::nodes::assertion::Modality::Actual,
        valid_from_unix_nanos: Some(T0),
        valid_to_unix_nanos: None,
        supersedes,
        evidence,
        extractor_id: 3,
        is_symmetric: false,
        sealed_properties: vec![],
        subject: None,
        extracted_at_unix_nanos: T0,
        space_id: aid(1),
        namespace_id: brain_core::NamespaceId::from(9),
        session_id: brain_core::SessionId::DEFAULT,
        relation_type_intern_hint: None,
    }
}

#[test]
fn scenario_h_relation_link_supersede_tombstone_replays() {
    use brain_metadata::tables::relation::{RELATION_BY_EVIDENCE_TABLE, RELATION_METADATA_TABLE};

    let env = Env::new();

    let r1 = relid(1);
    let r2 = relid(2);
    let r3 = relid(3);
    let ty = seed_relation_prereqs(&env.open_meta(), &[2, 3, 4, 5, 6]);

    // r1: fresh create with one evidence memory.
    let mem_a = MemoryId::pack(1, 50, 1);
    let mem_b = MemoryId::pack(1, 51, 1);
    let create_a = relation_link_payload(1, 2, 3, None, r1, vec![mem_a], ty);

    // r2: supersedes r1, two evidence memories.
    let mut create_b = relation_link_payload(2, 2, 3, Some(r1), r1, vec![mem_b, mem_a], ty);
    create_b.extracted_at_unix_nanos = T0 + 100;

    // r3: fresh create that will be tombstoned at the end.
    let create_c = relation_link_payload(3, 5, 6, None, r3, vec![], ty);

    env.write_wal_records(vec![
        record(WalPayload::RelationLink(create_a), T0),
        record(
            WalPayload::RelationSupersede(RelationSupersedePayload {
                old_relation_id: r1,
                new: create_b,
            }),
            T0 + 100,
        ),
        record(WalPayload::RelationLink(create_c), T0 + 200),
        record(
            WalPayload::RelationTombstone(RelationTombstonePayload {
                relation_id: r3,
                reason: "stale".into(),
                at_unix_nanos: T0 + 300,
                space_id: aid(1),
                namespace_id: brain_core::NamespaceId::from(9),
            }),
            T0 + 300,
        ),
    ]);

    let mut arena = env.open_arena();
    let meta = env.open_meta();
    let (report, _alloc) =
        recover(&mut arena, &env.wal_dir, SHARD_UUID, &OneStore::of(&meta)).expect("recover");
    assert_eq!(report.records_replayed, 4);
    assert_eq!(report.records_discarded, 0);

    let rtxn = meta.read_txn().unwrap();

    // Sidecar invariants.
    let sidecar = rtxn.open_table(RELATION_METADATA_TABLE).unwrap();
    let m_r1 = sidecar.get(&r1.to_bytes()).unwrap().unwrap().value();
    assert_eq!(m_r1.is_current, 0, "r1 superseded ⇒ is_current=0");
    assert_eq!(m_r1.superseded_by_bytes, Some(r2.to_bytes()));
    // valid_to defaults to the supersede record's timestamp when not
    // pinned explicitly by the writer.
    assert_eq!(m_r1.valid_to_unix_nanos, Some(T0 + 100));

    let m_r2 = sidecar.get(&r2.to_bytes()).unwrap().unwrap().value();
    assert_eq!(m_r2.is_current, 1);
    assert_eq!(m_r2.supersedes_bytes, Some(r1.to_bytes()));
    assert_eq!(m_r2.chain_root_bytes, r1.to_bytes());
    assert_eq!(m_r2.version, 2);
    assert_eq!(m_r2.evidence_inline.len(), 2);

    let m_r3 = sidecar.get(&r3.to_bytes()).unwrap().unwrap().value();
    assert_eq!(m_r3.tombstoned, 1);
    assert_eq!(m_r3.is_current, 0);
    assert_eq!(m_r3.tombstoned_at_unix_nanos, Some(T0 + 300));

    // Unified-edge rows: r1 and r2 each contribute one edge (asymmetric
    // typed relation = single forward row + single reverse mirror).
    // r3 is tombstoned but the edge row stays.
    let edges = rtxn.open_table(EDGES_TABLE).unwrap();
    assert_eq!(edges.iter().unwrap().count(), 3);

    // Evidence reverse index: r1 cites mem_a (1 row); r2 cites mem_b
    // + mem_a (2 rows); r3 cites nothing.
    let by_ev = rtxn.open_table(RELATION_BY_EVIDENCE_TABLE).unwrap();
    assert_eq!(by_ev.iter().unwrap().count(), 3);
}

// ---------------------------------------------------------------------------
// Scenario I — opaque-body entity_create replay (the PhaseBody path).
//
// Regression: the live server failed WAL recovery on restart whenever any
// entity_create had been written ("entity_create decode: typed-graph body
// failed rkyv validation: pointer out of bounds"). The relation path
// (Scenario H) is first-class and never exercised the opaque-body codec, so
// the gap shipped. This drives an EntityCreate PhaseBody record through the
// real Wal::append → recover loop and asserts the entity row lands.
// ---------------------------------------------------------------------------

#[test]
fn scenario_i_entity_create_phase_body_replays() {
    use brain_metadata::entity::ops::entity_get;
    use brain_metadata::recovery::phase_bodies::encode_entity_create;
    use brain_metadata::tables::entity::EntityMetadata;
    use brain_storage::wal::kinds::WalRecordKind;
    use brain_storage::wal::payload::PhaseBodyRecord;

    let env = Env::new();

    // Person type (id=1) is seeded by the system schema at MetadataDb::open.
    let entity_id = ent(7);
    let scope =
        brain_metadata::RowScope::from_bytes(brain_core::NamespaceId::SYSTEM.raw(), [0xAB; 16]);
    let keys = brain_metadata::tables::entity_mention::fixture_entity_keys();
    let tag = brain_metadata::tables::entity_mention::NameTagKey::name_tag(
        &keys,
        brain_core::EntityTypeId::from(1),
        "priya patel",
    )
    .expect("fixture keys hold a tag key");
    // The identity row plus the mention that created it. The row carries
    // no name — a replay that lost the mention would rebuild the id and
    // the tag and never recover the spelling — and a non-empty attribute
    // blob rides the mention for the same reason.
    let body = encode_entity_create(&brain_metadata::recovery::phase_bodies::EntityCreateBody {
        row: EntityMetadata::new_identity(entity_id, scope, brain_core::EntityTypeId::from(1), tag),
        mention: brain_metadata::recovery::phase_bodies::MentionBody {
            subject: brain_metadata::tables::entity_mention::FIXTURE_SUBJECT.to_bytes(),
            session_id: brain_core::SessionId::DEFAULT.raw(),
            memory_id: brain_core::MemoryId::from_raw(1).to_be_bytes(),
            recorded_at_unix_nanos: T0,
            spelling: "Priya Patel".into(),
            attributes_blob: vec![1, 2, 3, 4],
        },
    });

    // Isolation check: the framing layer must hand recovery byte-identical
    // body bytes. A mismatch here localizes the bug to encode/decode framing
    // rather than the rkyv codec.
    let payload = WalPayload::PhaseBody(PhaseBodyRecord::new(
        WalRecordKind::EntityCreate,
        aid(1),
        body.clone(),
    ));
    let framed = WalRecord::from_typed(Lsn(1), 0, T0, 1, &payload);
    let encoded = framed.encode();
    match WalRecord::decode_one(&encoded).unwrap() {
        brain_storage::wal::record::DecodeOutcome::Record { record, .. } => {
            match record.typed_payload().unwrap() {
                WalPayload::PhaseBody(r) => assert_eq!(
                    r.body, body,
                    "framing must preserve the opaque body byte-for-byte"
                ),
                other => panic!("expected PhaseBody, got {other:?}"),
            }
        }
        other => panic!("expected a decoded record, got {other:?}"),
    }

    // Reproduce production exactly: each create_entity emits TWO WAL
    // records under kind=EntityCreate — the durable rkyv row (above) and a
    // CBOR-encoded subscribe-replay event. The event record carries the
    // FLAG_SUBSCRIBE_EVENT bit; recovery must skip it (rkyv-decoding its
    // CBOR body is exactly the crash this test guards against).
    // Any non-rkyv body models the collision; recovery skips on the flag
    // before it ever tries to decode, so the bytes only need to be
    // something the rkyv codec would choke on (as the real CBOR body does).
    let cbor_event_body = b"\xa1ientity_idkPriya Patel".to_vec();
    let event_payload = WalPayload::PhaseBody(PhaseBodyRecord::new(
        WalRecordKind::EntityCreate,
        aid(1),
        cbor_event_body,
    ));
    let mut event_record = WalRecord::from_typed(Lsn(0), 0, T0 + 1, 1, &event_payload);
    event_record.flags = brain_storage::wal::record::FLAG_SUBSCRIBE_EVENT;

    // Full loop: append both via the real WAL, crash, recover.
    env.write_wal_records(vec![record(payload, T0), event_record]);

    let mut arena = env.open_arena();
    let meta = env.open_meta();
    let (report, _alloc) =
        recover(&mut arena, &env.wal_dir, SHARD_UUID, &OneStore::of(&meta)).expect("recover");
    assert_eq!(report.records_replayed, 1, "only the durable row replays");
    assert_eq!(
        report.records_skipped, 1,
        "the flagged subscribe-event record is skipped, not applied"
    );
    assert_eq!(report.records_discarded, 0);

    let rtxn = meta.read_txn().unwrap();
    let got = entity_get(&rtxn, &keys, entity_id)
        .unwrap()
        .expect("entity present after recovery");
    assert_eq!(
        got.canonical_name.as_deref(),
        Some("Priya Patel"),
        "the replay re-sealed the mention, so the entity is named again"
    );
    assert_eq!(got.attributes.as_bytes(), &[1, 2, 3, 4]);
}

/// `(segment_seq, first_lsn, last_lsn)` for each on-disk segment, oldest
/// first. Completed segments end immediately before the next segment starts;
/// the active segment remains open-ended because it can still receive WAL
/// records.
fn segment_ranges(wal_dir: &std::path::Path) -> Vec<(u64, u64, u64)> {
    let reader = WalReader::open(wal_dir, SHARD_UUID).unwrap();
    let infos: Vec<_> = reader
        .segments()
        .iter()
        .map(|s| (s.segment_seq, s.starting_lsn))
        .collect();
    infos
        .iter()
        .enumerate()
        .map(|(i, &(segment_seq, starting_lsn))| {
            let last = match infos.get(i + 1) {
                Some((_, next_starting_lsn)) => next_starting_lsn - 1,
                None => u64::MAX,
            };
            (segment_seq, starting_lsn, last)
        })
        .collect()
}

fn memory_keys(meta: &MetadataDb) -> std::collections::BTreeSet<[u8; 16]> {
    let rtxn = meta.read_txn().unwrap();
    let memories = rtxn.open_table(MEMORIES_TABLE).unwrap();
    memories
        .iter()
        .unwrap()
        .map(|entry| entry.unwrap().0.value())
        .collect()
}

#[test]
fn scenario_j_runtime_checkpoint_lets_retention_retire_the_oldest_segment() {
    let env = Env::new();
    env.write_wal_records_with_segment_size(segmented_encode_records(), 16 * 1024);
    let segments = segment_ranges(&env.wal_dir);
    assert!(
        segments.len() >= 3,
        "expected at least 3 WAL segments, got {}",
        segments.len()
    );

    let db = env.open_meta();
    assert_eq!(db.durable_lsn(), 0);
    let point = segments[0].2;
    db.record_checkpoint_end(
        point + 1,
        T0,
        &CheckpointEndPayload {
            checkpoint_id: 1,
            durable_lsn: point,
            arena_capacity: ARENA_CAPACITY_SLOTS,
        },
    )
    .unwrap();
    assert_eq!(MetadataSink::durable_lsn(&*db), point);
    assert!(segments[0].2 < point + 1);
    assert!(segments[1..].iter().all(|s| s.2 >= point));

    std::fs::remove_file(env.wal_dir.join(format!("{:010}.wal", segments[0].0))).unwrap();
    drop(db);
    let mut arena = env.open_arena();
    let reopened = env.open_meta();
    recover(
        &mut arena,
        &env.wal_dir,
        SHARD_UUID,
        &OneStore::of(&reopened),
    )
    .expect("recover");
    for (seq, _, _) in &segments[1..] {
        assert!(env.wal_dir.join(format!("{:010}.wal", seq)).exists());
    }
}

#[test]
fn scenario_k_crash_between_advancing_the_sink_and_deleting_still_replays() {
    let env = Env::new();
    env.write_wal_records_with_segment_size(segmented_encode_records(), 16 * 1024);
    let segments = segment_ranges(&env.wal_dir);
    assert!(
        segments.len() >= 3,
        "expected at least 3 WAL segments, got {}",
        segments.len()
    );
    let point = segments[0].2;
    {
        let db = env.open_meta();
        db.record_checkpoint_end(
            point + 1,
            T0,
            &CheckpointEndPayload {
                checkpoint_id: 1,
                durable_lsn: point,
                arena_capacity: ARENA_CAPACITY_SLOTS,
            },
        )
        .unwrap();
    }

    let mut arena = env.open_arena();
    let reopened = env.open_meta();
    assert_eq!(reopened.durable_lsn(), point);
    recover(
        &mut arena,
        &env.wal_dir,
        SHARD_UUID,
        &OneStore::of(&reopened),
    )
    .expect("first recover");
    let first_keys = memory_keys(&reopened);
    drop(reopened);

    std::fs::remove_file(env.wal_dir.join(format!("{:010}.wal", segments[0].0))).unwrap();
    let mut arena = env.open_arena();
    let reopened = env.open_meta();
    recover(
        &mut arena,
        &env.wal_dir,
        SHARD_UUID,
        &OneStore::of(&reopened),
    )
    .expect("second recover");
    let second_keys = memory_keys(&reopened);
    assert_eq!(first_keys, second_keys);
}

#[test]
fn scenario_l_sink_never_points_below_a_deleted_record() {
    let env = Env::new();
    env.write_wal_records_with_segment_size(segmented_encode_records(), 16 * 1024);
    let segments = segment_ranges(&env.wal_dir);
    assert!(
        segments.len() >= 3,
        "expected at least 3 WAL segments, got {}",
        segments.len()
    );
    let point = segments[0].2;
    {
        let db = env.open_meta();
        db.record_checkpoint_end(
            point + 1,
            T0,
            &CheckpointEndPayload {
                checkpoint_id: 1,
                durable_lsn: point,
                arena_capacity: ARENA_CAPACITY_SLOTS,
            },
        )
        .unwrap();
        for (seq, _, last_lsn) in &segments {
            if *last_lsn <= point {
                std::fs::remove_file(env.wal_dir.join(format!("{:010}.wal", seq))).unwrap();
            }
        }
    }

    let db = env.open_meta();
    for (_, _, deleted_last_lsn) in segments.iter().filter(|s| s.2 <= point) {
        assert!(*deleted_last_lsn <= MetadataSink::durable_lsn(&*db));
    }
    let mut arena = env.open_arena();
    let (report, _) = recover(&mut arena, &env.wal_dir, SHARD_UUID, &OneStore::of(&db)).unwrap();
    assert_eq!(report.records_skipped, 0);
    for (seq, _, _) in segments.iter().filter(|s| s.2 > point) {
        assert!(env.wal_dir.join(format!("{:010}.wal", seq)).exists());
    }
    let keys = memory_keys(&db);
    for (_, first_lsn, last_lsn) in segments.iter().filter(|s| s.2 > point) {
        let end_lsn = (*last_lsn).min(32);
        for lsn in *first_lsn..=end_lsn {
            assert!(
                keys.contains(&mid(lsn, 1).to_be_bytes()),
                "memory for surviving WAL record LSN {lsn} is missing"
            );
        }
    }
}

#[test]
fn scenario_m_without_a_recorded_checkpoint_every_segment_is_still_needed() {
    let env = Env::new();
    env.write_wal_records_with_segment_size(segmented_encode_records(), 16 * 1024);
    let segments = segment_ranges(&env.wal_dir);
    assert!(
        segments.len() >= 3,
        "expected at least 3 WAL segments, got {}",
        segments.len()
    );
    let db = env.open_meta();
    assert_eq!(
        db.durable_lsn(),
        0,
        "a log with no recorded checkpoint retires nothing"
    );
    let mut arena = env.open_arena();
    let (report, _) = recover(&mut arena, &env.wal_dir, SHARD_UUID, &OneStore::of(&db)).unwrap();
    assert_eq!(
        report.records_skipped, 0,
        "every record is still needed, so recovery replays the whole log"
    );
    assert_eq!(report.records_replayed, 32);
    assert_eq!(memory_keys(&db).len(), 32);
}

// ---------------------------------------------------------------------------
// Opening a replayed payload.
//
// Both `MemoryPayload` variants are ciphertext, so no assertion here compares
// stored bytes to a plaintext. Each of these takes the keying from the
// memory row's OWN scope, which is what the associated data binds — and which
// is the scope the PRODUCER sealed under, since replay copies a record's text
// in. Replay opens the WAL embedding to seal its frame, and produces its
// write-artifact bundle under the same owning key.
// ---------------------------------------------------------------------------

/// One memory's sealed text, opened against its own row's scope.
fn open_text(
    rtxn: &redb::ReadTransaction,
    meta: &MetadataDb,
    id: brain_core::MemoryId,
) -> Option<Vec<u8>> {
    let row = memory_row(rtxn, id)?;
    brain_metadata::TextReader::open(rtxn, meta.subject_keys(), row_scope(&row))
        .unwrap()
        .get_of_row(&row)
        .unwrap()
        .map(|b| b.to_vec())
}

/// One memory's sealed embedding, opened the same way.
fn open_vector(
    rtxn: &redb::ReadTransaction,
    meta: &MetadataDb,
    id: brain_core::MemoryId,
) -> Option<Vec<u8>> {
    let row = memory_row(rtxn, id)?;
    brain_metadata::memory_frames::MemoryFrameReader::new(meta, rtxn, row_scope(&row))
        .get_of_row(&row)
        .unwrap()
        .map(|v| v.into_iter().flat_map(f32::to_le_bytes).collect())
}

/// One memory's sealed write-artifact bundle, opened the same way.
fn open_bundle(
    rtxn: &redb::ReadTransaction,
    meta: &MetadataDb,
    id: brain_core::MemoryId,
) -> Option<Vec<u8>> {
    let row = memory_row(rtxn, id)?;
    brain_metadata::ArtifactReader::open(rtxn, meta.subject_keys(), row_scope(&row))
        .unwrap()
        .get_of_row(&row)
        .unwrap()
        .map(|b| b.to_vec())
}

fn memory_row(
    rtxn: &redb::ReadTransaction,
    id: brain_core::MemoryId,
) -> Option<brain_metadata::tables::memory::MemoryMetadata> {
    Some(
        rtxn.open_table(MEMORIES_TABLE)
            .unwrap()
            .get(&id.to_be_bytes())
            .unwrap()?
            .value(),
    )
}

fn row_scope(row: &brain_metadata::tables::memory::MemoryMetadata) -> brain_metadata::RowScope {
    brain_metadata::RowScope::from_bytes(row.namespace_id, row.space_id_bytes)
}
/// The stores a replay in this file routes through: ONE store, standing in for
/// both the shard store and every tenant these fixtures name.
///
/// Routing is by the namespace a record's own field names, and these fixtures
/// name a different tenant per fixture byte. All of them resolve to the single
/// store under test, because what these scenarios assert is WAL mechanics —
/// segment rollover, transaction brackets, checkpoints, idempotent replay — and
/// what a replay reconstructs, never which file a row lands in. A one-store
/// fixture is the one place the shard store and a namespace store are
/// legitimately the same file. The file that asserts the separation is
/// `restart_reconstruction.rs`, and it routes to real per-namespace stores.
///
/// Holds a shared handle rather than opening its own: redb takes an exclusive
/// lock per file, so the router cannot open a store the test already has open.
struct OneStore<'a> {
    db: std::sync::Arc<MetadataDb>,
    owner: Option<(
        &'a brain_metadata::PublishedSpaceRecords,
        brain_metadata::SpacePlacement,
    )>,
}

impl<'a> OneStore<'a> {
    fn of(store: &std::sync::Arc<MetadataDb>) -> Self {
        Self {
            db: std::sync::Arc::clone(store),
            owner: None,
        }
    }

    fn grouped(
        store: &std::sync::Arc<MetadataDb>,
        pin: &'a brain_metadata::PublishedSpaceRecords,
        placement: brain_metadata::SpacePlacement,
    ) -> Self {
        Self {
            db: std::sync::Arc::clone(store),
            owner: Some((pin, placement)),
        }
    }
}

impl RecoverySinks for OneStore<'_> {
    fn apply_space_transaction(
        &self,
        lsn: Lsn,
        group: &SpaceTransactionPayload,
    ) -> Result<(), brain_storage::recovery::MetadataSinkError> {
        let (pin, active) = self.owner.ok_or_else(|| {
            brain_storage::recovery::MetadataSinkError::ScopeMismatch(
                "no exact-space owner in recovery fixture".into(),
            )
        })?;
        pin.commit_space_transaction_without_keys(
            &self.db,
            group.local_namespace(),
            active,
            lsn,
            group,
        )?;
        Ok(())
    }

    fn durable_lsn(&self) -> u64 {
        MetadataSink::durable_lsn(self.db.as_ref())
    }

    fn namespace_sink(
        &self,
        _namespace: brain_core::NamespaceId,
    ) -> Result<std::sync::Arc<dyn MetadataSink>, SinkRouteError> {
        Ok(std::sync::Arc::clone(&self.db) as std::sync::Arc<dyn MetadataSink>)
    }

    fn shard_sink(&self) -> std::sync::Arc<dyn MetadataSink> {
        std::sync::Arc::clone(&self.db) as std::sync::Arc<dyn MetadataSink>
    }

    fn phase_body_namespace(
        &self,
        _record: &brain_storage::wal::payload::PhaseBodyRecord,
    ) -> Result<brain_core::NamespaceId, SinkRouteError> {
        // Every namespace resolves to the one store here, so this answer never
        // chooses a file. Returning the system namespace rather than decoding
        // the body keeps the fixture independent of a body format it makes no
        // assertion about.
        Ok(brain_core::NamespaceId::SYSTEM)
    }
}
