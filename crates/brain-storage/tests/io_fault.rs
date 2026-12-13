//! I/O fault injection chaos test.
//!
//! Models a metadata-sink failure during recovery — the on-disk WAL
//! is healthy, but the downstream sink (e.g. redb) returns an error
//! when we try to apply a record. Verifies that:
//!
//! 1. `recover` propagates the sink error rather than silently
//!    swallowing it.
//! 2. No records past the failure point appear in the sink (no
//!    half-applied state).
//! 3. Repeating the recovery with a non-failing sink (after the
//!    transient fault clears) replays from the durable LSN and ends
//!    in a consistent state.
//!
//! An I/O error during recovery is an expected outcome: surfacing it
//! cleanly is the substrate's job, and the operator decides how to retry.

#![allow(clippy::cast_possible_truncation)]

use std::fs;
use std::path::Path;

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use brain_core::{MemoryId, MemoryKind, NamespaceId, RequestId, SessionId, SpaceId, VECTOR_DIM};
use brain_storage::arena::ArenaFile;
use brain_storage::recovery::{
    recover, MetadataSink, MetadataSinkError, RecoverySinks, SinkRouteError,
};
use brain_storage::wal::payload::PhaseBodyRecord;
use brain_storage::wal::{EncodePayload, Lsn, Wal, WalPayload, WalRecord};

const N_RECORDS: u64 = 20;

/// Stand-in length for one sealed payload. The codec requires only that
/// `sealed_text` be non-empty — a record with no sealed text is one no
/// encode path can write — so the value is free and the length is not.
const SEALED_TEXT_LEN: usize = 64;

/// The plaintext byte length the record states. It rides the record because
/// replay stamps it on the row it rebuilds and cannot measure a ciphertext.
const PLAINTEXT_LEN: u32 = 24;

/// The tenant every record here is written under. Named in both places a
/// record states a namespace — the payload field and the memory id — because
/// replay refuses a record whose two statements disagree.
const FIXTURE_NAMESPACE: u32 = 1;

fn shard_uuid() -> [u8; 16] {
    let mut u = [0u8; 16];
    u[0] = 0xC0;
    u[1] = 0xDE;
    u[15] = 0x42;
    u
}

fn bytes16_from(seed: u64) -> [u8; 16] {
    let lo = seed.to_le_bytes();
    let hi = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).to_le_bytes();
    let mut out = [0u8; 16];
    out[..8].copy_from_slice(&lo);
    out[8..].copy_from_slice(&hi);
    out
}

fn gen_record(slot: u64) -> WalRecord {
    let payload = EncodePayload {
        sealed_speaker: Vec::new(),
        memory_id: MemoryId::pack(FIXTURE_NAMESPACE, slot, 1),
        request_id: RequestId::from(bytes16_from(slot * 7 + 1)),
        space_id: SpaceId::from(bytes16_from(slot * 11 + 2)),
        namespace_id: NamespaceId::from(FIXTURE_NAMESPACE),
        session_id: SessionId(slot * 13 + 3),
        kind: MemoryKind::Episodic,
        salience_initial: 0.5,
        embedding_model_fp: bytes16_from(slot * 17 + 4),
        // Opaque bytes, and deliberately not a ciphertext. The encode path
        // seals the text and the embedding before the record is appended;
        // this layer links no cryptographic implementation and never
        // interprets either field, so a fixture here is a byte container.
        // What the test needs of these bytes is that a sink failure stops
        // the replay, which needs no key.
        sealed_text: vec![slot as u8 | 0x80; SEALED_TEXT_LEN],
        text_len: PLAINTEXT_LEN,
        sealed_vector: vec![slot as u8 | 0x40; VECTOR_DIM * 4],
        vector_dims: VECTOR_DIM as u16,
        edges: vec![],
        request_hash: [0; 32],
        response_payload: vec![],
        deduplicate: false,
        // No dedup opt-in, so no preimage: the BLAKE3 of the text rides the
        // record only for a write that asked to deduplicate, because replay
        // can no longer compute one from a sealed text.
        content_hash: None,
        occurred_at_unix_nanos: None,
        created_at_unix_nanos: 1_700_000_000_000_000_000,
        subject: None,
        tier: brain_core::TrustTier::Observed as u8,
    };
    WalRecord::from_typed(
        Lsn(0),
        0,
        1_700_000_000_000_000_000,
        slot,
        &WalPayload::Encode(payload),
    )
}

fn write_records(wal_dir: &Path) {
    let wal_dir_buf = wal_dir.to_path_buf();
    glommio::LocalExecutorBuilder::default()
        .name("io-fault-wal")
        .spawn(move || async move {
            let wal = Wal::create(&wal_dir_buf, shard_uuid())
                .await
                .expect("Wal::create");
            for slot in 0..N_RECORDS {
                wal.append(gen_record(slot)).await.expect("Wal::append");
            }
            wal.shutdown().await.expect("Wal::shutdown");
        })
        .expect("spawn")
        .join()
        .expect("join");
}

/// Sink that fails on the Nth `apply` call. Mirrors the InMemory
/// shape so successful applies still build up state — the test asserts
/// the partial-state property of recovery on error.
///
/// State is behind a mutex and an atomic because [`MetadataSink::apply`] takes
/// `&self`: a sink is reached through a shared handle, the way the real store
/// is, so recovery can resolve one per record.
struct FaultingSink {
    fail_at_call: usize,
    calls: AtomicUsize,
    durable_lsn: u64,
    applied_lsns: Mutex<Vec<u64>>,
}

impl FaultingSink {
    fn new(fail_at_call: usize) -> Self {
        Self {
            fail_at_call,
            calls: AtomicUsize::new(0),
            durable_lsn: 0,
            applied_lsns: Mutex::new(Vec::new()),
        }
    }

    /// The LSNs this sink applied, in replay order.
    fn applied_lsns(&self) -> Vec<u64> {
        self.applied_lsns
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }
}

impl MetadataSink for FaultingSink {
    fn durable_lsn(&self) -> u64 {
        self.durable_lsn
    }

    fn apply(&self, lsn: u64, _ts: u64, _payload: &WalPayload) -> Result<(), MetadataSinkError> {
        let calls = self.calls.fetch_add(1, Ordering::AcqRel) + 1;
        if calls == self.fail_at_call {
            return Err(MetadataSinkError::Transient(format!(
                "synthetic I/O fault at call #{calls}"
            )));
        }
        self.applied_lsns
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(lsn);
        Ok(())
    }
}

/// One `FaultingSink`, reached by routing.
///
/// This file's subject is what a sink's failure does to a replay, not which
/// store a record lands in, so one sink answers for the fixture's single
/// namespace. Every OTHER namespace is refused — the router registers one
/// tenant, it does not answer for any id. The shard arm points at the same
/// sink because no record here is shard-level, and wiring it anywhere else
/// would drop a future checkpoint record from the call count this file
/// asserts on.
struct FaultingSinks {
    sink: Arc<FaultingSink>,
}

impl FaultingSinks {
    fn new(fail_at_call: usize) -> Self {
        Self {
            sink: Arc::new(FaultingSink::new(fail_at_call)),
        }
    }

    fn sink(&self) -> &FaultingSink {
        &self.sink
    }
}

impl RecoverySinks for FaultingSinks {
    fn durable_lsn(&self) -> u64 {
        self.sink.durable_lsn()
    }

    fn namespace_sink(
        &self,
        namespace: NamespaceId,
    ) -> Result<Arc<dyn MetadataSink>, SinkRouteError> {
        if namespace.raw() != FIXTURE_NAMESPACE {
            return Err(SinkRouteError::UnknownNamespace(namespace.raw()));
        }
        Ok(Arc::clone(&self.sink) as Arc<dyn MetadataSink>)
    }

    fn shard_sink(&self) -> Arc<dyn MetadataSink> {
        Arc::clone(&self.sink) as Arc<dyn MetadataSink>
    }

    fn phase_body_namespace(
        &self,
        record: &PhaseBodyRecord,
    ) -> Result<NamespaceId, SinkRouteError> {
        // This file writes no phase body. Refusing rather than guessing keeps
        // a record that grows one from being replayed into whichever store
        // happened to be at hand.
        Err(SinkRouteError::UnreadableBody {
            kind: record.kind.as_u8(),
            reason: "this fixture writes no phase body".to_string(),
        })
    }
}

fn run_recover(wal_dir: &Path, arena_path: &Path, sinks: &FaultingSinks) -> Result<(), String> {
    let mut arena = ArenaFile::open(arena_path, shard_uuid(), 256).expect("arena open");
    match recover(&mut arena, wal_dir, shard_uuid(), sinks) {
        Ok(_summary) => Ok(()),
        Err(e) => Err(format!("recover: {e:?}")),
    }
}

#[test]
fn recovery_propagates_sink_error_at_fixed_call() {
    let tmp = tempfile::tempdir().expect("tmp");
    let arena_path = tmp.path().join("arena.bin");
    let wal_dir = tmp.path().join("wal");
    fs::create_dir_all(&wal_dir).expect("mkdir");
    let _arena = ArenaFile::open(&arena_path, shard_uuid(), 256).expect("arena pre-create");
    write_records(&wal_dir);

    let sinks = FaultingSinks::new(5);
    let result = run_recover(&wal_dir, &arena_path, &sinks);

    assert!(result.is_err(), "recovery should propagate the sink error");
    let applied = sinks.sink().applied_lsns();
    assert_eq!(
        applied.len(),
        4,
        "sink saw exactly 4 successful applies before the 5th-call failure (got: {applied:?})",
    );
}

#[test]
fn recovery_replays_cleanly_after_sink_recovers() {
    let tmp = tempfile::tempdir().expect("tmp");
    let arena_path = tmp.path().join("arena.bin");
    let wal_dir = tmp.path().join("wal");
    fs::create_dir_all(&wal_dir).expect("mkdir");
    let _arena = ArenaFile::open(&arena_path, shard_uuid(), 256).expect("arena pre-create");
    write_records(&wal_dir);

    // First attempt fails partway.
    let failing = FaultingSinks::new(10);
    let _ = run_recover(&wal_dir, &arena_path, &failing);
    assert!(
        failing.sink().applied_lsns().len() < N_RECORDS as usize,
        "failing sink should not have applied all records"
    );

    // Second attempt with a non-failing sink, starting from zero
    // (operator's "I rebuilt the sink, retry" path). The WAL is
    // unchanged on disk so replay should run to completion.
    let clean = FaultingSinks::new(usize::MAX);
    let result = run_recover(&wal_dir, &arena_path, &clean);
    assert!(
        result.is_ok(),
        "fresh sink replay should succeed: {result:?}"
    );
    assert_eq!(
        clean.sink().applied_lsns().len(),
        N_RECORDS as usize,
        "fresh sink saw all {} records on replay",
        N_RECORDS
    );
}

#[test]
fn first_call_failure_yields_zero_partial_state() {
    let tmp = tempfile::tempdir().expect("tmp");
    let arena_path = tmp.path().join("arena.bin");
    let wal_dir = tmp.path().join("wal");
    fs::create_dir_all(&wal_dir).expect("mkdir");
    let _arena = ArenaFile::open(&arena_path, shard_uuid(), 256).expect("arena pre-create");
    write_records(&wal_dir);

    let sinks = FaultingSinks::new(1);
    let result = run_recover(&wal_dir, &arena_path, &sinks);

    assert!(result.is_err());
    let applied = sinks.sink().applied_lsns();
    assert!(
        applied.is_empty(),
        "sink saw no successful applies (got: {applied:?})",
    );
}
