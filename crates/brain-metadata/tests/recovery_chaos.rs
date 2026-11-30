//! Chaos tests for recovery of typed-relation payloads
//! under partial WAL writes, replay idempotency, and corruption
//! diagnostics on a tombstone without its sidecar.
//!
//! These tests deliberately corrupt or truncate the WAL on disk
//! between write and recover so the recovery path's CRC + sidecar
//! invariants are exercised in the same way a real mid-fsync crash
//! would surface them.

use std::fs::OpenOptions;
use std::path::PathBuf;

use brain_core::{
    EdgeKind, EdgeKindRef, EdgeOrigin, EntityId, MemoryId, MemoryKind, NodeRef, RelationId,
    RelationTypeId, RequestId, SessionId, SpaceId,
};
use brain_metadata::tables::edge::EDGES_TABLE;
use brain_metadata::tables::memory::MEMORIES_TABLE;
use brain_metadata::tables::memory_artifacts::MEMORY_ARTIFACTS_TABLE;
use brain_metadata::tables::memory_vector::MEMORY_VECTORS_TABLE;
use brain_metadata::tables::relation::{RELATION_BY_EVIDENCE_TABLE, RELATION_METADATA_TABLE};
use brain_metadata::tables::text::TEXTS_TABLE;
use brain_metadata::{MemoryPayload, MemoryPayloadError, MetadataDb, RowScope};
use brain_storage::arena::ArenaSet;
use brain_storage::recovery::{recover, MetadataSink, RecoverySinks, SinkRouteError};
use brain_storage::wal::payload::{
    EncodePayload, LinkPayload, RelationLinkPayload, RelationTombstonePayload, WalPayload,
};
use brain_storage::wal::record::{Lsn, WalRecord};
use brain_storage::wal::wal::Wal;
use redb::ReadableTable;

const SHARD_UUID: [u8; 16] = [0xCD; 16];
const ARENA_CAPACITY_SLOTS: u64 = 64;
const T0: u64 = 1_700_000_000_000_000_000;

// ---------------------------------------------------------------------------
// Test environment.
// ---------------------------------------------------------------------------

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

    fn write_wal_records(&self, records: Vec<WalRecord>) {
        let wal_dir = self.wal_dir.clone();
        glommio::LocalExecutorBuilder::default()
            .name("chaos-wal")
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

    /// A store with a space-key source and **no payload key source at all**.
    ///
    /// The space keys are there because an `Encode` replay touches the
    /// registry, which mints one. The absence of a payload key source is the
    /// deliberate half, and it is now load-bearing rather than incidental:
    /// replay copies a record's sealed text and embedding in without a key,
    /// so these boots land ciphertext into a store that cannot read a byte of
    /// it — which is the position **I5** says a store whose key was destroyed
    /// is in. Attaching a key source here to make a fixture convenient would
    /// delete that coverage.
    fn open_meta(&self) -> std::sync::Arc<MetadataDb> {
        std::sync::Arc::new(
            MetadataDb::open(&self.meta_path)
                .expect("open metadata")
                .with_space_keys(std::sync::Arc::new(brain_metadata::InMemorySpaceKeys::new())),
        )
    }

    fn open_arena(&self) -> ArenaSet {
        ArenaSet::new(self.shard_root(), SHARD_UUID, ARENA_CAPACITY_SLOTS, None)
    }

    /// Where the per-space arenas live: beside the WAL.
    fn shard_root(&self) -> PathBuf {
        self.arena_path.with_file_name("shard")
    }

    /// Truncate the first WAL segment to `total_bytes` (including the
    /// 4 KB segment header). Simulates a crash where the fsync did not
    /// complete past the truncation point.
    fn truncate_first_segment_to(&self, total_bytes: u64) {
        let path = self.wal_dir.join("0000000000.wal");
        let f = OpenOptions::new().write(true).open(&path).unwrap();
        f.set_len(total_bytes).unwrap();
        let _ = f.sync_all();
    }

    fn first_segment_size(&self) -> u64 {
        let path = self.wal_dir.join("0000000000.wal");
        std::fs::metadata(&path).unwrap().len()
    }
}

fn record(payload: WalPayload, ts: u64) -> WalRecord {
    WalRecord::from_typed(Lsn(0), 0, ts, 0, &payload)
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

fn relid(byte: u8) -> RelationId {
    let mut b = [0u8; 16];
    b[0] = 0xA0;
    b[15] = byte;
    RelationId::from(b)
}

fn ent(byte: u8) -> EntityId {
    let mut b = [0u8; 16];
    b[15] = byte;
    EntityId::from(b)
}

/// The scope a record naming tenant `byte` is sealed against, and the scope a
/// reader has to present to open one: the associated data binds the namespace,
/// the space and the row id.
fn record_scope(byte: u8) -> RowScope {
    RowScope::new(brain_core::NamespaceId::from(u32::from(byte)), aid(byte))
}

/// The text the fixture seals for tenant `byte`.
fn chaos_text(byte: u8) -> String {
    format!("chaos {byte}")
}

/// One ENCODE record, with its text and embedding **sealed by the fixture**.
///
/// The fixture holds a key and the store these records replay into does not,
/// and that asymmetry is the scenario rather than an oversight: the write
/// happened on a shard that had keys, and the boot replaying the log may not.
/// Replay copies the ciphertext either way, which is why it lands.
///
/// The record names no subject, so both payloads are under the space-level
/// payload key — cover and not erasure.
fn encode_payload(slot: u64, byte: u8) -> EncodePayload {
    let keys = brain_metadata::tables::entity_mention::fixture_entity_keys();
    let sealed = brain_metadata::recovery::memory::seal_encode_payloads(
        Some(&keys as &dyn brain_metadata::SubjectDataKeys),
        record_scope(byte),
        mid(slot, 1),
        None,
        &chaos_text(byte),
        &vec![0.0f32; brain_core::VECTOR_DIM],
    )
    .expect("the fixture key source holds the space-level payload key");
    EncodePayload {
        memory_id: mid(slot, 1),
        request_id: rid(byte),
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
        request_hash: [byte; 32],
        response_payload: vec![],
        deduplicate: false,
        // No dedup opt-in, so no preimage: the BLAKE3 of the text rides the
        // record only for a write that asked to deduplicate, because replay
        // can no longer compute one from a sealed text.
        content_hash: None,
        occurred_at_unix_nanos: None,
        subject: None,
        tier: brain_core::TrustTier::Observed as u8,
    }
}

/// Register the endpoints and the relation type a `RelationLink` replay reads
/// out of the store, then return the interned type id. A relation create
/// replays only against a store that already holds both.
fn seed_relation_prereqs(meta: &MetadataDb) -> RelationTypeId {
    use brain_core::{Cardinality, Entity, EntityType};
    use brain_metadata::entity::ops::{entity_put_named, normalize_name};
    use brain_metadata::relation::types::relation_type_intern;
    use brain_metadata::{DeclScope, RowScope};

    let scope = RowScope::from_bytes(7, <[u8; 16]>::from(aid(7)));
    let wtxn = meta.write_txn().unwrap();
    for byte in [1u8, 2] {
        let name = format!("endpoint-{byte}");
        let entity = Entity::new_active(
            ent(byte),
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
            brain_metadata::tables::entity_mention::FIXTURE_SUBJECT,
            SessionId::DEFAULT,
            brain_core::MemoryId::from_raw(1),
            T0,
        )
        .unwrap();
    }
    let ty = relation_type_intern(
        &wtxn,
        DeclScope::base("chaos"),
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

fn sample_relation_link(rid_byte: u8, ty: RelationTypeId) -> RelationLinkPayload {
    RelationLinkPayload {
        relation_id: relid(rid_byte),
        from: NodeRef::Entity(ent(1)),
        to: NodeRef::Entity(ent(2)),
        relation_type_id: ty,
        chain_root: relid(rid_byte),
        confidence: 0.9,
        valid_from_unix_nanos: Some(T0),
        valid_to_unix_nanos: None,
        supersedes: None,
        evidence: vec![mid(10, 1), mid(11, 1)],
        extractor_id: 3,
        is_symmetric: false,
        sealed_properties: Vec::new(),
        subject: None,
        extracted_at_unix_nanos: T0,
        space_id: aid(7),
        namespace_id: brain_core::NamespaceId::from(7),
        session_id: brain_core::SessionId::DEFAULT,
        relation_type_intern_hint: None,
    }
}

// ---------------------------------------------------------------------------
// Test 1 — kill mid-RelationLink: the truncated record fails CRC, and the
// prior two records replay cleanly. The sidecar must NOT contain the
// partial relation.
// ---------------------------------------------------------------------------

#[test]
fn truncated_relation_link_rejected_prior_records_replay() {
    let env = Env::new();

    let p1 = encode_payload(1, 1);
    let p2 = encode_payload(2, 2);

    // First write only the two Encodes — measure where the WAL
    // ends after them. The third (RelationLink) record then writes
    // into bytes [encodes_end, encodes_end + rl_size]. Truncating
    // to encodes_end + (rl_size / 2) guarantees we cut INSIDE the
    // RelationLink record without touching the prior two.
    env.write_wal_records(vec![
        record(WalPayload::Encode(p1.clone()), T0),
        record(WalPayload::Encode(p2.clone()), T0 + 1),
    ]);
    let encodes_end = env.first_segment_size();
    // Reset WAL and rewrite with all three records.
    std::fs::remove_dir_all(&env.wal_dir).unwrap();
    env.write_wal_records(vec![
        record(WalPayload::Encode(p1.clone()), T0),
        record(WalPayload::Encode(p2.clone()), T0 + 1),
        record(
            WalPayload::RelationLink(sample_relation_link(0xA1, RelationTypeId::from(7))),
            T0 + 2,
        ),
    ]);
    let full_end = env.first_segment_size();
    assert!(
        full_end > encodes_end,
        "RelationLink record must add bytes (got encodes_end={encodes_end}, full_end={full_end})",
    );
    // Truncate mid-RelationLink: keep `encodes_end + 8` bytes (just
    // past the 2 Encodes + a few bytes of the relation record's
    // header so its CRC is guaranteed to fail).
    env.truncate_first_segment_to(encodes_end + 8);

    let mut arena = env.open_arena();
    let meta = env.open_meta();
    let result = recover(&mut arena, &env.wal_dir, SHARD_UUID, &OneStore::of(&meta));

    // Recovery treats the truncated tail as "no more records" — the
    // CRC check fails and the reader stops, surfacing a report with
    // the 2 prior records replayed and the partial discarded (or
    // returning an error if the truncation lands inside the record
    // header). Either outcome is acceptable; what is NOT acceptable
    // is the partial relation appearing in the sidecar.
    let report = result.expect("truncated tail: recovery stops, does not panic");
    assert!(
        report.records_replayed >= 2,
        "first two Encode records must replay (got {})",
        report.records_replayed,
    );

    let rtxn = meta.read_txn().unwrap();
    let mems = rtxn.open_table(MEMORIES_TABLE).unwrap();
    assert!(mems.get(&mid(1, 1).to_be_bytes()).unwrap().is_some());
    assert!(mems.get(&mid(2, 1).to_be_bytes()).unwrap().is_some());

    // RELATION_METADATA_TABLE is created lazily on first apply. If
    // the partial RelationLink had landed it would exist; not
    // existing is the strongest possible evidence that the truncated
    // record was rejected before sink dispatch.
    match rtxn.open_table(RELATION_METADATA_TABLE) {
        Ok(sidecar) => {
            assert!(
                sidecar.get(&relid(0xA1).to_bytes()).unwrap().is_none(),
                "partial RelationLink record must NOT land in the sidecar",
            );
        }
        Err(redb::TableError::TableDoesNotExist(_)) => {
            // Best outcome — the table was never created because no
            // relation ever applied successfully.
        }
        Err(e) => panic!("unexpected redb error reading sidecar: {e:?}"),
    }

    // EDGES_TABLE is also created lazily; not existing implies zero
    // edges, which is exactly what we want for this assertion.
    match rtxn.open_table(EDGES_TABLE) {
        Ok(t) => assert_eq!(t.iter().unwrap().count(), 0, "no edges from partial replay"),
        Err(redb::TableError::TableDoesNotExist(_)) => {}
        Err(e) => panic!("unexpected redb error: {e:?}"),
    }
}

// ---------------------------------------------------------------------------
// Test 2 — atomicity: a complete RelationLink that has not yet been
// applied to redb must, on recovery, land as a *single* atomic unit —
// edge row + sidecar + evidence index either ALL appear or NONE do.
// We test the "ALL appear" leg directly (the WAL is intact, recovery
// runs); the "NONE" leg is tested by Test 1.
// ---------------------------------------------------------------------------

#[test]
fn complete_relation_link_recovers_atomically() {
    let env = Env::new();

    let ty = seed_relation_prereqs(&env.open_meta());
    let rel = sample_relation_link(0xB2, ty);
    let rid_bytes = rel.relation_id.to_bytes();

    env.write_wal_records(vec![record(WalPayload::RelationLink(rel), T0)]);

    let mut arena = env.open_arena();
    let meta = env.open_meta();
    let report =
        recover(&mut arena, &env.wal_dir, SHARD_UUID, &OneStore::of(&meta)).expect("recover");
    assert_eq!(report.records_replayed, 1);

    let rtxn = meta.read_txn().unwrap();

    // Sidecar row.
    let sidecar = rtxn.open_table(RELATION_METADATA_TABLE).unwrap();
    assert!(
        sidecar.get(&rid_bytes).unwrap().is_some(),
        "sidecar present"
    );

    // Unified edge row (one forward — asymmetric typed relation, no
    // mirror).
    let edges = rtxn.open_table(EDGES_TABLE).unwrap();
    assert_eq!(edges.iter().unwrap().count(), 1, "one forward edge");

    // Evidence index — two evidence memories in `sample_relation_link`.
    let by_ev = rtxn.open_table(RELATION_BY_EVIDENCE_TABLE).unwrap();
    assert_eq!(by_ev.iter().unwrap().count(), 2, "evidence index entries");
}

// ---------------------------------------------------------------------------
// Test 3 — replay idempotency: applying the same WAL twice produces the
// same end state. Counts unchanged on the second pass, no duplicate
// evidence rows.
// ---------------------------------------------------------------------------

#[test]
fn replay_idempotent_relation_link_no_duplicates() {
    let env = Env::new();

    let ty = seed_relation_prereqs(&env.open_meta());
    let rel = sample_relation_link(0xC3, ty);
    env.write_wal_records(vec![
        record(WalPayload::Encode(encode_payload(20, 5)), T0),
        record(WalPayload::RelationLink(rel.clone()), T0 + 1),
        record(
            WalPayload::Link(LinkPayload {
                source: NodeRef::Memory(mid(20, 1)),
                target: NodeRef::Memory(mid(21, 1)),
                edge_kind: EdgeKindRef::Builtin(EdgeKind::Caused),
                weight: 0.5,
                origin: EdgeOrigin::Explicit,
                // The scope of the memory `encode_payload(20, 5)` wrote —
                // the only tenant whose link can reach it. Slot 21 was
                // never encoded, which is the absent-endpoint case the edge
                // replay has always carried through.
                space_id: aid(5),
                namespace_id: brain_core::NamespaceId::from(5),
            }),
            T0 + 2,
        ),
    ]);

    // First recover.
    let counts_after_first = {
        let mut arena = env.open_arena();
        let meta = env.open_meta();
        let report = recover(&mut arena, &env.wal_dir, SHARD_UUID, &OneStore::of(&meta))
            .expect("first recover");
        assert_eq!(report.records_replayed, 3);

        let rtxn = meta.read_txn().unwrap();
        let edges = rtxn
            .open_table(EDGES_TABLE)
            .unwrap()
            .iter()
            .unwrap()
            .count();
        let sidecar = rtxn
            .open_table(RELATION_METADATA_TABLE)
            .unwrap()
            .iter()
            .unwrap()
            .count();
        let by_ev = rtxn
            .open_table(RELATION_BY_EVIDENCE_TABLE)
            .unwrap()
            .iter()
            .unwrap()
            .count();
        (edges, sidecar, by_ev)
    };

    // Second recover on the same metadata file + same WAL. Without
    // a CheckpointEnd in the WAL, durable_lsn stays at 0 and every
    // record re-applies — but redb's `insert` overwrites by key so
    // the final state must be byte-identical (no duplicate rows).
    {
        let mut arena = env.open_arena();
        let meta = env.open_meta();
        let report = recover(&mut arena, &env.wal_dir, SHARD_UUID, &OneStore::of(&meta))
            .expect("second recover");
        assert_eq!(report.records_replayed, 3, "all 3 records re-apply");
    }

    let counts_after_second = {
        let meta = env.open_meta();
        let rtxn = meta.read_txn().unwrap();
        let edges = rtxn
            .open_table(EDGES_TABLE)
            .unwrap()
            .iter()
            .unwrap()
            .count();
        let sidecar = rtxn
            .open_table(RELATION_METADATA_TABLE)
            .unwrap()
            .iter()
            .unwrap()
            .count();
        let by_ev = rtxn
            .open_table(RELATION_BY_EVIDENCE_TABLE)
            .unwrap()
            .iter()
            .unwrap()
            .count();
        (edges, sidecar, by_ev)
    };

    assert_eq!(
        counts_after_first, counts_after_second,
        "second-pass counts must equal first-pass counts (idempotent replay)",
    );
}

// ---------------------------------------------------------------------------
// Test 4 — a tombstone naming no sidecar is a skip, and the boot completes.
// The write path refused the tombstone and the WAL already held the record,
// so the one guarantee that matters is that replay writes no row AND the
// shard still starts. Verified through the full recover() pipeline, not just
// the in-memory sink.
// ---------------------------------------------------------------------------

#[test]
fn tombstone_without_sidecar_is_skipped_and_the_boot_completes() {
    let env = Env::new();

    let ghost = relid(0xFF);
    env.write_wal_records(vec![record(
        WalPayload::RelationTombstone(RelationTombstonePayload {
            relation_id: ghost,
            reason: "no prior create".into(),
            at_unix_nanos: T0,
            space_id: aid(0xAA),
            namespace_id: brain_core::NamespaceId::from(5),
        }),
        T0,
    )]);

    {
        let mut arena = env.open_arena();
        let meta = env.open_meta();
        let report = recover(&mut arena, &env.wal_dir, SHARD_UUID, &OneStore::of(&meta))
            .expect("a refused tombstone must not fail the boot");
        assert_eq!(report.records_replayed, 1);
        assert_eq!(report.records_discarded, 0);

        let rtxn = meta.read_txn().unwrap();
        let sidecar = rtxn.open_table(RELATION_METADATA_TABLE).unwrap();
        assert!(
            sidecar.get(&ghost.to_bytes()).unwrap().is_none(),
            "replay must not invent a row for the relation the write path refused",
        );
        assert_eq!(
            sidecar.iter().unwrap().count(),
            0,
            "and must not retire some other relation instead",
        );
    }

    // The shard accepts the next boot too — the skip is not a one-off
    // tolerance that a re-replay turns back into a failure.
    let mut arena = env.open_arena();
    let meta = env.open_meta();
    recover(&mut arena, &env.wal_dir, SHARD_UUID, &OneStore::of(&meta)).expect("second boot");
}

// ---------------------------------------------------------------------------
// Helper smoke test — ensures the truncation helper actually shrinks the
// file. If a future redb / glommio upgrade changes the on-disk segment
// naming, this catches it before the chaos tests silently degrade into
// no-ops.
// ---------------------------------------------------------------------------

#[test]
fn truncation_helper_shrinks_first_segment() {
    let env = Env::new();
    env.write_wal_records(vec![record(WalPayload::Encode(encode_payload(1, 1)), T0)]);
    let before = env.first_segment_size();
    assert!(before > 4096, "segment must be larger than the header");
    env.truncate_first_segment_to(4096);
    let after = env.first_segment_size();
    assert_eq!(after, 4096);
}

// ---------------------------------------------------------------------------
// A boot with no payload key.
//
// Every test above replays into a store with no payload key source, which was
// incidental while replay SEALED its payloads — a store with no key wrote
// none, so there was nothing to say. Now replay COPIES, so the ciphertext
// lands and the store cannot open it. **I5** puts a store with no key source
// in the same position as one whose key was destroyed, so this is the one
// place in this file where that state is the subject rather than the setting.
// ---------------------------------------------------------------------------

/// A payload whose key is not in the store is **present and refused**, never
/// absent.
///
/// This is the distinction the whole mechanism rests on, and the two answers
/// are not interchangeable: *the key that opens this is gone* is provable
/// where *there was never anything here* is indistinguishable from a write
/// that never happened. §9a asks a later unwrap for the first, so replay
/// copies a record's ciphertext in rather than skipping it.
///
/// Four claims:
///
/// - the memory ROW is rebuilt, which §3c requires for every `ENCODE`, and
///   the boot completes — one unreadable payload must not make a shard
///   unbootable;
/// - the text and the embedding are PRESENT, and under the SPACE half of the
///   key tree, because the record names no subject;
/// - a READ of either refuses with `NoSpaceKey`, not `Ok(None)`;
/// - the write-artifact BUNDLE is absent, because it is the one payload class
///   replay PRODUCES rather than copies and so the one class that still needs
///   a key it does not have.
#[test]
fn a_boot_with_no_payload_key_copies_the_ciphertext_in_and_the_read_refuses() {
    let env = Env::new();
    let byte = 9u8;
    let id = mid(60, 1);
    env.write_wal_records(vec![record(
        WalPayload::Encode(encode_payload(60, byte)),
        T0,
    )]);

    let mut arena = env.open_arena();
    let meta = env.open_meta();
    let report = recover(&mut arena, &env.wal_dir, SHARD_UUID, &OneStore::of(&meta))
        .expect("a payload this store cannot read must not fail the boot");
    assert_eq!(report.records_replayed, 1);

    let rtxn = meta.read_txn().unwrap();
    assert!(
        rtxn.open_table(MEMORIES_TABLE)
            .unwrap()
            .get(&id.to_be_bytes())
            .unwrap()
            .is_some(),
        "the memory row is rebuilt: §3c requires one for every ENCODE",
    );
    assert!(
        matches!(
            rtxn.open_table(TEXTS_TABLE)
                .unwrap()
                .get(&id.to_be_bytes())
                .unwrap()
                .expect("the record's text is copied in, not skipped")
                .value(),
            MemoryPayload::Space(_)
        ),
        "a record naming no subject lands under the space half of the key tree",
    );
    assert!(
        matches!(
            rtxn.open_table(MEMORY_VECTORS_TABLE)
                .unwrap()
                .get(&id.to_be_bytes())
                .unwrap()
                .expect("the record's embedding is copied in, not skipped")
                .value(),
            MemoryPayload::Space(_)
        ),
        "and so does its embedding",
    );
    assert_eq!(
        brain_metadata::TextReader::open(&rtxn, meta.subject_keys(), record_scope(byte))
            .unwrap()
            .get(id)
            .err(),
        Some(MemoryPayloadError::NoSpaceKey),
        "the read says the key that opens this is gone — not that nothing is \
         stored, which is the answer that proves nothing",
    );
    assert_eq!(
        brain_metadata::VectorReader::open(&rtxn, meta.subject_keys(), record_scope(byte))
            .unwrap()
            .get(id)
            .err(),
        Some(MemoryPayloadError::NoSpaceKey),
        "and the embedding refuses on the same terms",
    );
    assert!(
        rtxn.open_table(MEMORY_ARTIFACTS_TABLE)
            .unwrap()
            .get(&id.to_be_bytes())
            .unwrap()
            .is_none(),
        "the write-artifact bundle is the one class replay PRODUCES rather \
         than copies, so it is the one class a missing key leaves out",
    );
}
/// The stores a replay in this file routes through: ONE store, standing in for
/// both the shard store and every tenant these fixtures name.
///
/// Routing is by the namespace a record's own field names, and these fixtures
/// name several — tenant 5, tenant 7, a per-byte tenant. All of them resolve to
/// the single store under test, because what this file asserts is what a replay
/// RECONSTRUCTS and what it REFUSES, never which file a row lands in. A
/// one-store fixture is the one place the shard store and a namespace store are
/// legitimately the same file. The file that asserts the separation is
/// `restart_reconstruction.rs`, and it routes to real per-namespace stores.
///
/// Holds a shared handle rather than opening its own: redb takes an exclusive
/// lock per file, so the router cannot open a store the test already has open.
struct OneStore(std::sync::Arc<MetadataDb>);

impl OneStore {
    fn of(store: &std::sync::Arc<MetadataDb>) -> Self {
        Self(std::sync::Arc::clone(store))
    }
}

impl RecoverySinks for OneStore {
    fn durable_lsn(&self) -> u64 {
        MetadataSink::durable_lsn(self.0.as_ref())
    }

    fn namespace_sink(
        &self,
        _namespace: brain_core::NamespaceId,
    ) -> Result<std::sync::Arc<dyn MetadataSink>, SinkRouteError> {
        Ok(std::sync::Arc::clone(&self.0) as std::sync::Arc<dyn MetadataSink>)
    }

    fn shard_sink(&self) -> std::sync::Arc<dyn MetadataSink> {
        std::sync::Arc::clone(&self.0) as std::sync::Arc<dyn MetadataSink>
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
