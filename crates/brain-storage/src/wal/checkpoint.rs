//! Checkpoint writer.
//!
//! Implements the procedure:
//!
//! 1. Write `CHECKPOINT_BEGIN` to the WAL (durable on return).
//! 2. `msync(MS_SYNC)` the whole arena so every pre-checkpoint slot write
//!    reaches stable storage.
//! 3. Write `CHECKPOINT_END(durable_lsn = target_lsn)` to the WAL.
//!
//! A caller that retires WAL segments must record the checkpoint with the
//! metadata sink before removing them, because the sink's durable point is
//! where recovery resumes.
//!
//! The exact-space records covered by that durable point include the active
//! schema generation, committed memory ingestion time, sealed source context,
//! canonical assertion sets and receipts, and the scoped identities in their
//! relationships and projections. The metadata snapshot retains those records
//! at the durable LSN using their committed representations.
//!
//! No production call site: the shard's snapshot path writes the same
//! three steps itself, so that the arena borrow never spans an `.await`.
//! Only this crate's tests call [`write_checkpoint`].

use std::time::{SystemTime, UNIX_EPOCH};

use crate::arena::file::ArenaFile;
use crate::wal::payload::{CheckpointBeginPayload, CheckpointEndPayload, WalPayload};
use crate::wal::record::{Lsn, WalRecord};
use crate::wal::wal::{Wal, WalError};

// ---------------------------------------------------------------------------
// Public types.
// ---------------------------------------------------------------------------

/// Caller-supplied input to [`write_checkpoint`].
#[derive(Debug, Clone, Copy)]
pub struct CheckpointPlan {
    /// Monotonic id, assigned by the caller (typically a checkpoint worker).
    pub checkpoint_id: u64,
    /// The LSN this checkpoint promises is durable in arena + metadata.
    ///
    /// `None` → use `wal.next_lsn() - 1` at call time (the LSN of the
    /// most recent durably-written record).
    pub target_lsn: Option<u64>,
}

/// Returned by [`write_checkpoint`] on success.
#[derive(Debug, Clone, Copy)]
pub struct CheckpointReport {
    pub checkpoint_id: u64,
    pub durable_lsn: u64,
    pub lsn_begin: u64,
    pub lsn_end: u64,
    pub arena_capacity_at_checkpoint: u64,
    pub started_at_unix_nanos: u64,
    pub completed_at_unix_nanos: u64,
}

#[derive(thiserror::Error, Debug)]
pub enum CheckpointError {
    #[error("WAL error during checkpoint: {0}")]
    Wal(#[from] WalError),

    #[error("arena msync failed: {source}")]
    Msync {
        #[source]
        source: std::io::Error,
    },
}

// ---------------------------------------------------------------------------
// write_checkpoint.
// ---------------------------------------------------------------------------

/// Write a checkpoint.
///
/// On success, the WAL contains `CHECKPOINT_BEGIN` followed by
/// `CHECKPOINT_END(durable_lsn)` records, and every arena page that was
/// dirty when the `msync` ran is durable. The caller must record the
/// checkpoint with the metadata sink before retiring covered WAL segments;
/// the sink's durable point is where recovery resumes.
///
/// If the arena `msync` fails, `CHECKPOINT_END` is not written and the
/// caller receives [`CheckpointError::Msync`]. The next recovery sees a
/// `CHECKPOINT_BEGIN` without a matching `END` and ignores it —
/// the previous checkpoint stays valid.
pub async fn write_checkpoint(
    wal: &Wal,
    arena: &ArenaFile,
    plan: CheckpointPlan,
) -> Result<CheckpointReport, CheckpointError> {
    let started_at_unix_nanos = unix_nanos_now();
    let target_lsn = plan.target_lsn.unwrap_or_else(|| {
        // The most recently durably-written LSN (or 0 if no records).
        wal.next_lsn().saturating_sub(1)
    });
    let arena_capacity = arena.capacity_slots();

    // Step 1: CHECKPOINT_BEGIN.
    let begin_payload = WalPayload::CheckpointBegin(CheckpointBeginPayload {
        checkpoint_id: plan.checkpoint_id,
        started_at_unix_nanos,
    });
    let begin_record = WalRecord::from_typed(Lsn(0), 0, started_at_unix_nanos, 0, &begin_payload);
    let lsn_begin = wal.append(begin_record).await?.raw();

    // Step 3: msync arena.
    arena
        .msync_all()
        .map_err(|source| CheckpointError::Msync { source })?;

    // Step 6: CHECKPOINT_END.
    let end_payload = WalPayload::CheckpointEnd(CheckpointEndPayload {
        checkpoint_id: plan.checkpoint_id,
        durable_lsn: target_lsn,
        arena_capacity,
    });
    let end_record = WalRecord::from_typed(Lsn(0), 0, unix_nanos_now(), 0, &end_payload);
    let lsn_end = wal.append(end_record).await?.raw();

    let completed_at_unix_nanos = unix_nanos_now();
    Ok(CheckpointReport {
        checkpoint_id: plan.checkpoint_id,
        durable_lsn: target_lsn,
        lsn_begin,
        lsn_end,
        arena_capacity_at_checkpoint: arena_capacity,
        started_at_unix_nanos,
        completed_at_unix_nanos,
    })
}

fn unix_nanos_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0)
}

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

// Tests instantiate `Wal` + `ArenaFile`. Gated out under miri.
#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use crate::arena::file::{ArenaFile, MSYNC_ALL_CALLS};
    use crate::recovery::{recover, RecoverySinks, RoutedInMemorySinks};
    use crate::wal::payload::EncodePayload;
    use crate::wal::record::WalRecord;
    use crate::wal::segment::{glommio_run, WalSegment};
    use brain_core::{MemoryId, MemoryKind, RequestId, SessionId, SpaceId};
    use std::path::{Path, PathBuf};
    use std::sync::atomic::Ordering;

    fn uuid(byte: u8) -> [u8; 16] {
        [byte; 16]
    }

    /// Open an arena and WAL on glommio for the test body. After the
    /// body finishes (or panics), shuts down the WAL and returns the arena
    /// (mmap stays alive across the executor handoff because `ArenaFile`
    /// is Send and we drop it on the test thread).
    fn fresh_arena(dir: &tempfile::TempDir, capacity: u64) -> ArenaFile {
        ArenaFile::open(dir.path().join("arena.bin"), uuid(1), capacity).unwrap()
    }

    fn fresh_wal_dir(parent: &Path) -> PathBuf {
        let p = parent.join("wal");
        std::fs::create_dir_all(&p).unwrap();
        p
    }

    /// The tenant every record in this file is written under. Named in both
    /// places a record states a namespace — the payload field and the memory
    /// id — because replay refuses a record whose two statements disagree.
    const FIXTURE_NAMESPACE: u32 = 1;

    fn encode_record(slot: u64) -> WalRecord {
        let memory_id = MemoryId::pack(FIXTURE_NAMESPACE, slot, 1);
        let p = EncodePayload {
            sealed_source_context: vec![0xAB; 72],
            memory_id,
            request_id: RequestId::from([0u8; 16]),
            space_id: SpaceId::from([0u8; 16]),
            namespace_id: brain_core::NamespaceId::from(FIXTURE_NAMESPACE),
            session_id: SessionId(0),
            kind: MemoryKind::Episodic,
            salience_initial: 0.5,
            embedding_model_fp: [0; 16],
            // Opaque bytes, deliberately not ciphertext: brain-metadata holds
            // the seal and is DOWNSTREAM of this crate, so sealing here would
            // need a dev-dep cycle. Non-empty because decode refuses a record
            // with no sealed text — no encode path can write one.
            sealed_text: vec![0xAA; 48],
            text_len: 5,
            sealed_vector: vec![0u8; brain_core::VECTOR_DIM * 4 + 28],
            vector_dims: brain_core::VECTOR_DIM as u16,
            edges: vec![],
            request_hash: [0; 32],
            response_payload: vec![],
            deduplicate: false,
            content_hash: None,
            created_at_unix_nanos: 1_700_000_000_000_000_000,
            subject: None,
            tier: brain_core::TrustTier::Observed as u8,
        };
        WalRecord::from_typed(
            Lsn(0),
            0,
            1_700_000_000_000_000_000,
            0,
            &WalPayload::Encode(p),
        )
    }

    // ----- Basic mechanics ------------------------------------------------

    #[test]
    fn write_checkpoint_on_fresh_wal() {
        let dir = tempfile::tempdir().unwrap();
        let wal_dir = fresh_wal_dir(dir.path());
        let arena_path = dir.path().join("arena.bin");
        let arena = ArenaFile::open(&arena_path, uuid(1), 16).unwrap();
        let report = glommio_run(move || async move {
            let wal = Wal::create(&wal_dir, uuid(1)).await.unwrap();
            let r = write_checkpoint(
                &wal,
                &arena,
                CheckpointPlan {
                    checkpoint_id: 1,
                    target_lsn: None,
                },
            )
            .await
            .unwrap();
            wal.shutdown().await.unwrap();
            r
        });
        assert_eq!(report.checkpoint_id, 1);
        assert_eq!(report.durable_lsn, 0);
        assert_eq!(report.lsn_begin, 1);
        assert_eq!(report.lsn_end, 2);
        assert_eq!(report.arena_capacity_at_checkpoint, 16);
    }

    #[test]
    fn target_lsn_defaults_to_last_written() {
        let dir = tempfile::tempdir().unwrap();
        let wal_dir = fresh_wal_dir(dir.path());
        let arena = ArenaFile::open(dir.path().join("arena.bin"), uuid(1), 32).unwrap();
        let report = glommio_run(move || async move {
            let wal = Wal::create(&wal_dir, uuid(1)).await.unwrap();
            for slot in 0..10 {
                wal.append(encode_record(slot)).await.unwrap();
            }
            let r = write_checkpoint(
                &wal,
                &arena,
                CheckpointPlan {
                    checkpoint_id: 7,
                    target_lsn: None,
                },
            )
            .await
            .unwrap();
            wal.shutdown().await.unwrap();
            r
        });
        assert_eq!(report.durable_lsn, 10);
        assert_eq!(report.lsn_begin, 11);
        assert_eq!(report.lsn_end, 12);
    }

    #[test]
    fn explicit_target_lsn_is_honored() {
        let dir = tempfile::tempdir().unwrap();
        let wal_dir = fresh_wal_dir(dir.path());
        let arena = ArenaFile::open(dir.path().join("arena.bin"), uuid(1), 32).unwrap();
        let report = glommio_run(move || async move {
            let wal = Wal::create(&wal_dir, uuid(1)).await.unwrap();
            for slot in 0..10 {
                wal.append(encode_record(slot)).await.unwrap();
            }
            let r = write_checkpoint(
                &wal,
                &arena,
                CheckpointPlan {
                    checkpoint_id: 7,
                    target_lsn: Some(5),
                },
            )
            .await
            .unwrap();
            wal.shutdown().await.unwrap();
            r
        });
        assert_eq!(report.durable_lsn, 5);
    }

    // ----- Recovery integration (phase doc done-when) --------------------

    #[test]
    fn checkpoint_advances_recovery_start_point() {
        let dir = tempfile::tempdir().unwrap();
        let wal_dir = fresh_wal_dir(dir.path());
        let wal_dir_c = wal_dir.clone();
        let arena = ArenaFile::open(dir.path().join("arena.bin"), uuid(1), 32).unwrap();
        glommio_run(move || async move {
            let wal = Wal::create(&wal_dir_c, uuid(1)).await.unwrap();
            for slot in 0..10 {
                wal.append(encode_record(slot)).await.unwrap();
            }
            write_checkpoint(
                &wal,
                &arena,
                CheckpointPlan {
                    checkpoint_id: 1,
                    target_lsn: None,
                },
            )
            .await
            .unwrap();
            wal.shutdown().await.unwrap();
        });

        // First recovery on a fresh sink — replays everything; the sink
        // ends with durable_lsn=10 from the CHECKPOINT_END payload.
        let mut arena = fresh_arena(&dir, 32);
        let sink = RoutedInMemorySinks::for_namespace(FIXTURE_NAMESPACE);
        let (report1, _) = recover(&mut arena, &wal_dir, uuid(1), &sink).unwrap();
        assert_eq!(report1.records_replayed, 12);
        assert_eq!(sink.durable_lsn(), 10);
        let applied = sink.applied_everywhere();
        let WalPayload::Encode(body) = &applied[&1] else {
            panic!("expected the source memory before the checkpoint");
        };
        assert_eq!(body.sealed_source_context, vec![0xAB; 72]);
        assert_eq!(body.created_at_unix_nanos, 1_700_000_000_000_000_000);

        let mut arena = fresh_arena(&dir, 32);
        let (report2, _) = recover(&mut arena, &wal_dir, uuid(1), &sink).unwrap();
        assert_eq!(report2.records_skipped, 10);
        assert_eq!(report2.records_replayed, 2);
        assert_eq!(sink.durable_lsn(), 10);
        assert_eq!(sink.applied_everywhere(), applied);
    }

    #[test]
    fn multiple_checkpoints_recovery_uses_latest() {
        let dir = tempfile::tempdir().unwrap();
        let wal_dir = fresh_wal_dir(dir.path());
        let wal_dir_c = wal_dir.clone();
        let arena = ArenaFile::open(dir.path().join("arena.bin"), uuid(1), 32).unwrap();
        glommio_run(move || async move {
            let wal = Wal::create(&wal_dir_c, uuid(1)).await.unwrap();
            for slot in 0..10 {
                wal.append(encode_record(slot)).await.unwrap();
            }
            write_checkpoint(
                &wal,
                &arena,
                CheckpointPlan {
                    checkpoint_id: 1,
                    target_lsn: None,
                },
            )
            .await
            .unwrap();
            for slot in 10..20 {
                wal.append(encode_record(slot)).await.unwrap();
            }
            write_checkpoint(
                &wal,
                &arena,
                CheckpointPlan {
                    checkpoint_id: 2,
                    target_lsn: None,
                },
            )
            .await
            .unwrap();
            wal.shutdown().await.unwrap();
        });

        let mut arena = fresh_arena(&dir, 32);
        let sink = RoutedInMemorySinks::for_namespace(FIXTURE_NAMESPACE);
        let _ = recover(&mut arena, &wal_dir, uuid(1), &sink).unwrap();
        assert_eq!(sink.durable_lsn(), 22);

        let mut arena = fresh_arena(&dir, 32);
        let (report, _) = recover(&mut arena, &wal_dir, uuid(1), &sink).unwrap();
        assert_eq!(report.records_skipped, 22);
        assert_eq!(report.records_replayed, 2);
        assert_eq!(sink.durable_lsn(), 22);
    }

    #[test]
    fn recovery_is_idempotent_across_multiple_runs() {
        let dir = tempfile::tempdir().unwrap();
        let wal_dir = fresh_wal_dir(dir.path());
        let wal_dir_c = wal_dir.clone();
        let arena = ArenaFile::open(dir.path().join("arena.bin"), uuid(1), 32).unwrap();
        glommio_run(move || async move {
            let wal = Wal::create(&wal_dir_c, uuid(1)).await.unwrap();
            for slot in 0..5 {
                wal.append(encode_record(slot)).await.unwrap();
            }
            write_checkpoint(
                &wal,
                &arena,
                CheckpointPlan {
                    checkpoint_id: 1,
                    target_lsn: None,
                },
            )
            .await
            .unwrap();
            wal.shutdown().await.unwrap();
        });

        let sink = RoutedInMemorySinks::for_namespace(FIXTURE_NAMESPACE);
        let mut reports = Vec::new();
        for _ in 0..3 {
            let mut arena = fresh_arena(&dir, 32);
            let (r, _) = recover(&mut arena, &wal_dir, uuid(1), &sink).unwrap();
            reports.push(r);
        }
        assert_eq!(reports[1].records_replayed, reports[2].records_replayed);
        assert_eq!(reports[1].records_skipped, reports[2].records_skipped);
        assert_eq!(sink.durable_lsn(), 5);
    }

    // ----- Failure handling ----------------------------------------------

    #[test]
    fn begin_without_end_does_not_advance_durable_lsn() {
        let dir = tempfile::tempdir().unwrap();
        let wal_dir = fresh_wal_dir(dir.path());
        let seg_path = wal_dir.join("0000000000.wal");
        let seg_path_c = seg_path.clone();
        glommio_run(move || async move {
            let mut seg = WalSegment::create_new(&seg_path_c, 0, 1, uuid(1))
                .await
                .unwrap();
            for slot in 0..3u64 {
                let mut r = encode_record(slot);
                r.lsn = Lsn(slot + 1);
                seg.append_record(&r).unwrap();
            }
            let begin = WalRecord::from_typed(
                Lsn(4),
                0,
                1_700_000_000_000_000_000,
                0,
                &WalPayload::CheckpointBegin(CheckpointBeginPayload {
                    checkpoint_id: 1,
                    started_at_unix_nanos: 1_700_000_000_000_000_000,
                }),
            );
            seg.append_record(&begin).unwrap();
            seg.flush().await.unwrap();
            seg.close().await.unwrap();
        });

        let mut arena = fresh_arena(&dir, 16);
        let sink = RoutedInMemorySinks::for_namespace(FIXTURE_NAMESPACE);
        let _ = recover(&mut arena, &wal_dir, uuid(1), &sink).unwrap();
        assert_eq!(sink.durable_lsn(), 0);
    }

    #[test]
    fn write_checkpoint_msyncs_the_arena() {
        MSYNC_ALL_CALLS.store(0, Ordering::SeqCst);
        let dir = tempfile::tempdir().unwrap();
        let wal_dir = fresh_wal_dir(dir.path());
        let arena = ArenaFile::open(dir.path().join("arena.bin"), uuid(1), 16).unwrap();
        glommio_run(move || async move {
            let wal = Wal::create(&wal_dir, uuid(1)).await.unwrap();
            write_checkpoint(
                &wal,
                &arena,
                CheckpointPlan {
                    checkpoint_id: 1,
                    target_lsn: None,
                },
            )
            .await
            .unwrap();
            wal.shutdown().await.unwrap();
        });
        let count = MSYNC_ALL_CALLS.load(Ordering::SeqCst);
        assert!(
            count >= 1,
            "expected at least one msync_all call, got {count}"
        );
    }

    // ----- Smoke ---------------------------------------------------------

    #[test]
    fn msync_all_on_fresh_arena_succeeds() {
        let dir = tempfile::tempdir().unwrap();
        let arena = fresh_arena(&dir, 16);
        arena.msync_all().unwrap();
    }
}
