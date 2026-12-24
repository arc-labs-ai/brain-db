//! WAL append → fsync → checkpoint → recovery, proven by the state replay leaves.
//!
//! Every test here reads back what recovery left behind — the records each
//! store received, the shard's durable point, the arena's slot metadata, the
//! segment files on disk and the LSN a reopened log hands out next — rather
//! than trusting a return value alone. The guarantees, by section:
//!
//! - `segment_boundaries`: a record that exactly fills a segment stays in it,
//!   one byte more rolls before the record, a record larger than a segment is
//!   refused without consuming an LSN, and an empty segment a crash left above
//!   the tail is removed on reopen so the next rollover can recreate it.
//! - `empty_logs`: a header-only log and a log holding only a checkpoint pair
//!   both recover to a coherent tail and next LSN.
//! - `checkpoint_crash`: a crash between `CHECKPOINT_BEGIN` and
//!   `CHECKPOINT_END` keeps the previous durable point; a checkpoint may claim
//!   the record before it but never itself, and never from inside a
//!   transaction.
//! - `torn_tail`: a last record torn at every byte offset — truncated or
//!   zero-filled — recovers exactly the prefix, and a torn commit discards its
//!   whole transaction.
//! - `checksum_position`: a checksum mismatch in the active segment's last
//!   record is a clean tail, one mid-segment cuts the log and reports the
//!   survivors, and any damage in a rolled-over segment refuses the boot.
//! - `lsn_accounting`: `next_lsn` and the shard's durable point after each of a
//!   chain of replays, and a log trimmed by retention resuming where it ended.
//! - `idempotence`: recovery is read-only on the log and replaying twice into
//!   the same stores and arena leaves the same state.
//! - `counters`: what each `RecoveryReport` counter counts, record by record.
//! - `preallocation`: the segment reservation never becomes log bytes, and a
//!   zero-filled reservation is a clean end only in the active segment.

#![allow(clippy::cast_possible_truncation)]

use std::fs;
use std::future::Future;
use std::path::{Path, PathBuf};

use brain_core::{MemoryId, MemoryKind, RequestId, SessionId, SpaceId, TxnId};
use brain_storage::arena::{ArenaFile, SlotAllocator};
use brain_storage::recovery::{
    recover, RecoveryError, RecoveryReport, RecoverySinks, RoutedInMemorySinks, WalTail,
};
use brain_storage::wal::checkpoint::{write_checkpoint, CheckpointPlan};
use brain_storage::wal::payload::PhaseBodyRecord;
use brain_storage::wal::{
    CheckpointBeginPayload, CheckpointEndPayload, DecodeFailure, EncodePayload, Lsn, SegmentInfo,
    TxnAbortPayload, TxnBeginPayload, TxnCommitPayload, Wal, WalConfig, WalError, WalPayload,
    WalReader, WalRecord, WalRecordError, WalRecordKind, WalSegment, WAL_SEGMENT_HEADER_LEN,
};
use brain_storage::WAL_SEGMENT_PREALLOCATE_BYTES;

// ---------------------------------------------------------------------------
// Fixture.
// ---------------------------------------------------------------------------

const SHARD: [u8; 16] = [0x5A; 16];
/// The tenant every `Encode` record is written under; routed to its own store.
const NS: u32 = 1;
const TS: u64 = 1_700_000_000_000_000_000;
/// Body length of the small shard-level filler record most tests use.
const BODY: usize = 24;
const HEADER: u64 = WAL_SEGMENT_HEADER_LEN as u64;

fn on_executor<F, Fut, T>(f: F) -> T
where
    F: FnOnce() -> Fut + Send + 'static,
    Fut: Future<Output = T> + 'static,
    T: Send + 'static,
{
    glommio::LocalExecutorBuilder::default()
        .name("deep-wal-recovery")
        .spawn(f)
        .expect("spawn glommio executor")
        .join()
        .expect("join glommio executor")
}

/// A shard-level `Audit` record: an opaque body that recovery routes to the
/// shard store and that leaves the arena untouched.
fn audit(body_len: usize, tag: u8) -> WalRecord {
    WalRecord::from_typed(
        Lsn(0),
        0,
        TS,
        0,
        &WalPayload::PhaseBody(PhaseBodyRecord::new(
            WalRecordKind::Audit,
            SpaceId::default(),
            vec![tag; body_len],
        )),
    )
}

fn small(tag: u8) -> WalRecord {
    audit(BODY, tag)
}

/// Encoded length of one [`small`] record.
fn rb() -> u64 {
    small(0).encoded_len() as u64
}

/// A tenant `Encode` record occupying `slot` in namespace [`NS`].
fn encode(slot: u64) -> WalRecord {
    let payload = EncodePayload {
        sealed_source_context: Vec::new(),
        memory_id: MemoryId::pack(NS, slot, 1),
        request_id: RequestId::from([slot as u8; 16]),
        space_id: SpaceId::from([3u8; 16]),
        namespace_id: brain_core::NamespaceId::from(NS),
        session_id: SessionId(slot),
        kind: MemoryKind::Episodic,
        salience_initial: 0.5,
        embedding_model_fp: [0xEE; 16],
        sealed_text: vec![slot as u8 | 0x80; 32],
        text_len: 16,
        sealed_vector: vec![slot as u8 | 0x40; brain_core::VECTOR_DIM * 4],
        vector_dims: brain_core::VECTOR_DIM as u16,
        edges: vec![],
        request_hash: [0; 32],
        response_payload: vec![],
        deduplicate: false,
        content_hash: None,
        created_at_unix_nanos: TS,
        subject: None,
        tier: brain_core::TrustTier::Observed as u8,
    };
    WalRecord::from_typed(Lsn(0), 0, TS + slot, 0, &WalPayload::Encode(payload))
}

fn txn(byte: u8) -> TxnId {
    TxnId::from([byte; 16])
}

fn txn_begin(id: TxnId, expected_record_count: u32) -> WalRecord {
    WalRecord::from_typed(
        Lsn(0),
        0,
        TS,
        0,
        &WalPayload::TxnBegin(TxnBeginPayload {
            txn_id: id,
            expected_record_count,
        }),
    )
}

fn txn_commit(id: TxnId) -> WalRecord {
    WalRecord::from_typed(
        Lsn(0),
        0,
        TS,
        0,
        &WalPayload::TxnCommit(TxnCommitPayload { txn_id: id }),
    )
}

fn txn_abort(id: TxnId) -> WalRecord {
    WalRecord::from_typed(
        Lsn(0),
        0,
        TS,
        0,
        &WalPayload::TxnAbort(TxnAbortPayload {
            txn_id: id,
            reason_code: 7,
        }),
    )
}

fn checkpoint_begin(checkpoint_id: u64) -> WalRecord {
    WalRecord::from_typed(
        Lsn(0),
        0,
        TS,
        0,
        &WalPayload::CheckpointBegin(CheckpointBeginPayload {
            checkpoint_id,
            started_at_unix_nanos: TS,
        }),
    )
}

fn checkpoint_end(checkpoint_id: u64, durable_lsn: u64) -> WalRecord {
    WalRecord::from_typed(
        Lsn(0),
        0,
        TS,
        0,
        &WalPayload::CheckpointEnd(CheckpointEndPayload {
            checkpoint_id,
            durable_lsn,
            arena_capacity: 64,
        }),
    )
}

/// Stamp LSNs `1..` on records written straight to a segment, bypassing `Wal`.
fn numbered(records: Vec<WalRecord>, first_lsn: u64) -> Vec<WalRecord> {
    records
        .into_iter()
        .enumerate()
        .map(|(index, mut record)| {
            record.lsn = Lsn(first_lsn + index as u64);
            record
        })
        .collect()
}

fn tight(records_per_segment: u64) -> WalConfig {
    WalConfig {
        max_segment_bytes: (HEADER + records_per_segment * rb()) as usize,
        max_total_bytes: usize::MAX,
    }
}

/// One shard's directory: `wal/` and an arena file beside it.
struct Shard {
    dir: tempfile::TempDir,
}

impl Shard {
    fn new() -> Self {
        let dir = tempfile::tempdir().expect("create shard directory");
        fs::create_dir_all(dir.path().join("wal")).expect("create WAL directory");
        Self { dir }
    }

    fn wal_dir(&self) -> PathBuf {
        self.dir.path().join("wal")
    }

    fn segment(&self, segment_seq: u64) -> PathBuf {
        self.wal_dir().join(format!("{segment_seq:010}.wal"))
    }

    fn arena(&self) -> ArenaFile {
        ArenaFile::open(self.dir.path().join("arena.bin"), SHARD, 64).expect("open arena")
    }

    fn recover(
        &self,
        sinks: &RoutedInMemorySinks,
    ) -> Result<(RecoveryReport, SlotAllocator), RecoveryError> {
        let mut arena = self.arena();
        recover(&mut arena, &self.wal_dir(), SHARD, sinks)
    }

    fn recover_ok(&self, sinks: &RoutedInMemorySinks) -> RecoveryReport {
        self.recover(sinks).expect("recovery succeeds").0
    }

    fn segments(&self) -> Vec<SegmentInfo> {
        WalReader::open(self.wal_dir(), SHARD)
            .expect("open WAL reader")
            .segments()
            .to_vec()
    }

    /// Append through a fresh `Wal`, each record awaited durable.
    fn append(&self, config: WalConfig, records: Vec<WalRecord>) -> Vec<u64> {
        let dir = self.wal_dir();
        on_executor(move || async move {
            let wal = Wal::create_with_config(&dir, SHARD, config)
                .await
                .expect("create WAL");
            let mut lsns = Vec::new();
            for record in records {
                lsns.push(wal.append(record).await.expect("append").raw());
            }
            wal.shutdown().await.expect("shut down WAL");
            lsns
        })
    }

    /// Write `records` (LSNs already set) straight into one segment file.
    fn write_segment(&self, segment_seq: u64, starting_lsn: u64, records: Vec<WalRecord>) {
        let path = self.segment(segment_seq);
        on_executor(move || async move {
            let mut segment = WalSegment::create_new(&path, segment_seq, starting_lsn, SHARD)
                .await
                .expect("create segment");
            for record in &records {
                segment.append_record(record).expect("buffer record");
            }
            segment.flush_durable().await.expect("flush segment");
            segment.close().await.expect("close segment");
        });
    }

    /// Reopen at the recovered tail, report the `next_lsn` the log opened at,
    /// then append `records` and shut down.
    fn reopen_and_append(
        &self,
        report: &RecoveryReport,
        config: WalConfig,
        records: Vec<WalRecord>,
    ) -> (u64, Vec<u64>) {
        let dir = self.wal_dir();
        let tail = report.tail.expect("a log with segments has a tail");
        let next_lsn = report.next_lsn;
        on_executor(move || async move {
            let wal = Wal::open_existing(&dir, SHARD, next_lsn, tail, config)
                .await
                .expect("reopen WAL");
            let opened_at = wal.next_lsn();
            let mut lsns = Vec::new();
            for record in records {
                lsns.push(wal.append(record).await.expect("append").raw());
            }
            wal.shutdown().await.expect("shut down WAL");
            (opened_at, lsns)
        })
    }
}

fn file_len(path: &Path) -> u64 {
    fs::metadata(path).expect("stat segment").len()
}

fn flip_byte(path: &Path, offset: u64) {
    let mut bytes = fs::read(path).expect("read segment");
    bytes[offset as usize] ^= 0x01;
    fs::write(path, bytes).expect("write segment");
}

fn truncate(path: &Path, len: u64) {
    fs::OpenOptions::new()
        .write(true)
        .open(path)
        .expect("open segment")
        .set_len(len)
        .expect("truncate segment");
}

fn shard_lsns(sinks: &RoutedInMemorySinks) -> Vec<u64> {
    sinks.shard().applied().keys().copied().collect()
}

fn tenant_lsns(sinks: &RoutedInMemorySinks) -> Vec<u64> {
    sinks
        .namespace(NS)
        .expect("tenant registered")
        .applied()
        .keys()
        .copied()
        .collect()
}

/// The shard's durable point, as recovery reads it.
fn durable(sinks: &RoutedInMemorySinks) -> u64 {
    RecoverySinks::durable_lsn(sinks)
}

fn tail(segment_seq: u64, offset: u64) -> Option<WalTail> {
    Some(WalTail {
        segment_seq,
        offset,
    })
}

// ---------------------------------------------------------------------------
// Segment boundaries.
// ---------------------------------------------------------------------------

mod segment_boundaries {
    use super::*;

    #[test]
    fn a_record_that_exactly_fills_a_segment_stays_in_it() {
        let shard = Shard::new();
        let lsns = shard.append(tight(3), (0..4).map(small).collect());
        assert_eq!(lsns, vec![1, 2, 3, 4]);

        let segments = shard.segments();
        assert_eq!(
            segments.len(),
            2,
            "the fourth record opens the second segment"
        );
        assert_eq!(segments[0].file_size, HEADER + 3 * rb());
        assert_eq!(segments[0].starting_lsn, 1);
        assert_eq!(segments[1].starting_lsn, 4);
        assert_eq!(segments[1].file_size, HEADER + rb());
    }

    #[test]
    fn one_byte_short_of_room_rolls_before_the_record() {
        let shard = Shard::new();
        let config = WalConfig {
            max_segment_bytes: (HEADER + 3 * rb() - 1) as usize,
            max_total_bytes: usize::MAX,
        };
        shard.append(config, (0..4).map(small).collect());

        let segments = shard.segments();
        assert_eq!(segments.len(), 2);
        assert_eq!(segments[0].file_size, HEADER + 2 * rb());
        assert_eq!(segments[1].starting_lsn, 3);
        assert_eq!(segments[1].file_size, HEADER + 2 * rb());
    }

    #[test]
    fn a_record_as_large_as_the_whole_capacity_gets_a_segment_of_its_own() {
        let shard = Shard::new();
        shard.append(tight(1), (0..3).map(small).collect());

        let segments = shard.segments();
        let starts: Vec<u64> = segments.iter().map(|s| s.starting_lsn).collect();
        assert_eq!(starts, vec![1, 2, 3]);
        for segment in &segments {
            assert_eq!(segment.file_size, HEADER + rb());
        }
    }

    #[test]
    fn a_record_one_byte_over_capacity_is_refused_without_consuming_an_lsn() {
        let shard = Shard::new();
        let config = WalConfig {
            max_segment_bytes: (HEADER + rb() - 1) as usize,
            max_total_bytes: usize::MAX,
        };
        let dir = shard.wal_dir();
        let (refusal, lsn_after_refusal, accepted) = on_executor(move || async move {
            let wal = Wal::create_with_config(&dir, SHARD, config)
                .await
                .expect("create WAL");
            let refusal = match wal.append(small(1)).await {
                Err(WalError::RecordExceedsSegmentLimit {
                    record_bytes,
                    segment_max,
                }) => Some((record_bytes, segment_max)),
                _ => None,
            };
            let lsn_after_refusal = wal.next_lsn();
            let accepted = wal.append(audit(BODY - 1, 2)).await.expect("fits").raw();
            wal.shutdown().await.expect("shut down WAL");
            (refusal, lsn_after_refusal, accepted)
        });

        assert_eq!(refusal, Some((rb() as usize, (HEADER + rb() - 1) as usize)));
        assert_eq!(lsn_after_refusal, 1, "a refused record takes no LSN");
        assert_eq!(accepted, 1);
        let segments = shard.segments();
        assert_eq!(segments.len(), 1, "a refusal opens no segment");
        assert_eq!(segments[0].file_size, HEADER + rb() - 1);
    }

    #[test]
    fn a_batch_crossing_the_boundary_splits_at_the_record_that_does_not_fit() {
        let shard = Shard::new();
        let dir = shard.wal_dir();
        let lsns = on_executor(move || async move {
            let wal = Wal::create_with_config(&dir, SHARD, tight(3))
                .await
                .expect("create WAL");
            let lsns = wal
                .append_many((0..5).map(small).collect())
                .await
                .expect("append batch");
            wal.shutdown().await.expect("shut down WAL");
            lsns.into_iter().map(Lsn::raw).collect::<Vec<_>>()
        });

        assert_eq!(lsns, vec![1, 2, 3, 4, 5]);
        let segments = shard.segments();
        assert_eq!(segments.len(), 2);
        assert_eq!(segments[0].file_size, HEADER + 3 * rb());
        assert_eq!(segments[1].starting_lsn, 4);
        assert_eq!(segments[1].file_size, HEADER + 2 * rb());
    }

    #[test]
    fn recovery_across_an_exactly_full_segment_resumes_in_the_last_segment() {
        let shard = Shard::new();
        shard.append(tight(3), (0..4).map(small).collect());

        let sinks = RoutedInMemorySinks::new();
        let report = shard.recover_ok(&sinks);
        assert_eq!(report.records_replayed, 4);
        assert_eq!(report.next_lsn, 5);
        assert_eq!(report.tail, tail(1, HEADER + rb()));
        assert_eq!(report.hole_discard, None);
        assert_eq!(shard_lsns(&sinks), vec![1, 2, 3, 4]);
    }

    #[test]
    fn an_empty_segment_left_above_the_tail_is_removed_so_the_next_rollover_recreates_it() {
        let shard = Shard::new();
        // A crash right after rollover created segment 1 and before any record
        // reached it.
        shard.write_segment(0, 1, numbered((0..3).map(small).collect(), 1));
        shard.write_segment(1, 4, Vec::new());

        let sinks = RoutedInMemorySinks::new();
        let report = shard.recover_ok(&sinks);
        assert_eq!(report.records_replayed, 3);
        assert_eq!(report.next_lsn, 4);
        assert_eq!(
            report.tail,
            tail(0, HEADER + 3 * rb()),
            "the tail is the last record, not the empty segment above it"
        );

        // Segment 0 is full under this config, so the append must roll and
        // create segment 1 afresh — which `create_new` refuses over a file.
        let (opened_at, lsns) = shard.reopen_and_append(&report, tight(3), vec![small(9)]);
        assert_eq!(opened_at, 4);
        assert_eq!(lsns, vec![4]);
        let segments = shard.segments();
        assert_eq!(segments.len(), 2);
        assert_eq!(segments[1].starting_lsn, 4);
        assert_eq!(segments[1].file_size, HEADER + rb());

        let again = RoutedInMemorySinks::new();
        assert_eq!(shard.recover_ok(&again).next_lsn, 5);
        assert_eq!(shard_lsns(&again), vec![1, 2, 3, 4]);
    }
}

// ---------------------------------------------------------------------------
// Empty logs.
// ---------------------------------------------------------------------------

mod empty_logs {
    use super::*;

    #[test]
    fn a_fresh_wal_is_one_header_only_segment_that_recovers_to_lsn_one() {
        let shard = Shard::new();
        shard.append(WalConfig::default(), Vec::new());
        assert_eq!(
            file_len(&shard.segment(0)),
            HEADER,
            "the reservation does not grow the logical length"
        );

        let sinks = RoutedInMemorySinks::new();
        let report = shard.recover_ok(&sinks);
        assert_eq!(
            report,
            RecoveryReport {
                records_replayed: 0,
                records_held: 0,
                records_skipped: 0,
                records_discarded: 0,
                next_lsn: 1,
                tail: tail(0, HEADER),
                hole_discard: None,
            }
        );
        assert!(sinks.applied_everywhere().is_empty());

        let (opened_at, lsns) =
            shard.reopen_and_append(&report, WalConfig::default(), vec![small(1)]);
        assert_eq!((opened_at, lsns), (1, vec![1]));
    }

    #[test]
    fn a_directory_without_segments_recovers_without_a_tail_and_takes_a_fresh_log() {
        let shard = Shard::new();
        let sinks = RoutedInMemorySinks::new();
        let report = shard.recover_ok(&sinks);
        assert_eq!(report.tail, None);
        assert_eq!(report.next_lsn, 1);

        assert_eq!(shard.append(WalConfig::default(), vec![small(1)]), vec![1]);
    }

    #[test]
    fn a_wal_holding_only_a_checkpoint_pair_replays_both_into_the_shard_store() {
        let shard = Shard::new();
        let dir = shard.wal_dir();
        let checkpoint_arena = ArenaFile::open(shard.dir.path().join("ckpt-arena.bin"), SHARD, 16)
            .expect("open checkpoint arena");
        let checkpoint = on_executor(move || async move {
            let wal = Wal::create(&dir, SHARD).await.expect("create WAL");
            let report = write_checkpoint(
                &wal,
                &checkpoint_arena,
                CheckpointPlan {
                    checkpoint_id: 1,
                    target_lsn: None,
                },
            )
            .await
            .expect("write checkpoint");
            wal.shutdown().await.expect("shut down WAL");
            (report.lsn_begin, report.lsn_end, report.durable_lsn)
        });
        assert_eq!(checkpoint, (1, 2, 0));

        let sinks = RoutedInMemorySinks::for_namespace(NS);
        let report = shard.recover_ok(&sinks);
        assert_eq!(report.records_replayed, 2);
        assert_eq!(report.records_skipped, 0);
        assert_eq!(report.next_lsn, 3);
        assert_eq!(report.tail, tail(0, file_len(&shard.segment(0))));

        let shard_rows = sinks.shard().applied();
        assert!(matches!(
            shard_rows.get(&1),
            Some(WalPayload::CheckpointBegin(_))
        ));
        assert!(matches!(
            shard_rows.get(&2),
            Some(WalPayload::CheckpointEnd(CheckpointEndPayload {
                durable_lsn: 0,
                ..
            }))
        ));
        assert!(
            tenant_lsns(&sinks).is_empty(),
            "a checkpoint is no tenant's row"
        );
        assert_eq!(durable(&sinks), 0);
    }
}

// ---------------------------------------------------------------------------
// A crash around a checkpoint.
// ---------------------------------------------------------------------------

mod checkpoint_crash {
    use super::*;

    #[test]
    fn a_crash_between_checkpoint_begin_and_end_keeps_the_previous_durable_point() {
        let shard = Shard::new();
        // E1 E2 CB3 CE4(→2) E5 CB6 — the crash lands before CE7.
        shard.append(
            WalConfig::default(),
            vec![
                encode(0),
                encode(1),
                checkpoint_begin(1),
                checkpoint_end(1, 2),
                encode(2),
                checkpoint_begin(2),
            ],
        );

        let sinks = RoutedInMemorySinks::for_namespace(NS);
        let first = shard.recover_ok(&sinks);
        assert_eq!(first.records_replayed, 6);
        assert_eq!(first.next_lsn, 7);
        assert_eq!(durable(&sinks), 2, "the open checkpoint moved nothing");

        let second = shard.recover_ok(&sinks);
        assert_eq!(second.records_skipped, 2);
        assert_eq!(second.records_replayed, 4);
        assert_eq!(second.next_lsn, 7);

        // The checkpoint completes after the restart.
        let (opened_at, lsns) =
            shard.reopen_and_append(&second, WalConfig::default(), vec![checkpoint_end(2, 5)]);
        assert_eq!((opened_at, lsns), (7, vec![7]));
        let third = shard.recover_ok(&sinks);
        assert_eq!(third.records_skipped, 2);
        assert_eq!(third.records_replayed, 5);
        assert_eq!(durable(&sinks), 5);
        assert_eq!(tenant_lsns(&sinks), vec![1, 2, 5]);
    }

    #[test]
    fn a_torn_checkpoint_end_is_dropped_and_its_begin_survives() {
        let shard = Shard::new();
        shard.append(
            WalConfig::default(),
            vec![
                encode(0),
                encode(1),
                checkpoint_begin(1),
                checkpoint_end(1, 2),
            ],
        );
        let segment = shard.segment(0);
        let end_len = checkpoint_end(1, 2).encoded_len() as u64;
        let begin_end_offset = file_len(&segment) - end_len;
        truncate(&segment, file_len(&segment) - 1);

        let sinks = RoutedInMemorySinks::for_namespace(NS);
        let report = shard.recover_ok(&sinks);
        assert_eq!(report.records_replayed, 3);
        assert_eq!(report.next_lsn, 4);
        assert_eq!(report.tail, tail(0, begin_end_offset));
        assert_eq!(durable(&sinks), 0);
        assert_eq!(shard_lsns(&sinks), vec![3]);
    }

    #[test]
    fn a_checkpoint_end_may_claim_the_record_before_it() {
        let shard = Shard::new();
        shard.write_segment(
            0,
            1,
            numbered(vec![checkpoint_begin(1), checkpoint_end(1, 1)], 1),
        );
        let sinks = RoutedInMemorySinks::new();
        let report = shard.recover_ok(&sinks);
        assert_eq!(report.next_lsn, 3);
        assert_eq!(durable(&sinks), 1);
    }

    #[test]
    fn a_checkpoint_end_claiming_its_own_lsn_is_refused() {
        let shard = Shard::new();
        shard.write_segment(
            0,
            1,
            numbered(vec![checkpoint_begin(1), checkpoint_end(1, 2)], 1),
        );
        let sinks = RoutedInMemorySinks::new();
        match shard.recover(&sinks) {
            Err(RecoveryError::InvalidCheckpointPrefix { lsn, durable_lsn }) => {
                assert_eq!((lsn, durable_lsn), (2, 2));
            }
            other => panic!("expected InvalidCheckpointPrefix, got {other:?}"),
        }
        assert_eq!(durable(&sinks), 0, "the refused end moved nothing");
    }

    #[test]
    fn a_checkpoint_end_inside_an_open_transaction_is_refused() {
        let shard = Shard::new();
        shard.write_segment(
            0,
            1,
            numbered(
                vec![txn_begin(txn(1), 3), small(1), checkpoint_end(1, 0)],
                1,
            ),
        );
        match shard.recover(&RoutedInMemorySinks::new()) {
            Err(RecoveryError::InvalidCheckpointPrefix { lsn, durable_lsn }) => {
                assert_eq!((lsn, durable_lsn), (3, 0));
            }
            other => panic!("expected InvalidCheckpointPrefix, got {other:?}"),
        }
    }
}

// ---------------------------------------------------------------------------
// Torn tail at every byte offset.
// ---------------------------------------------------------------------------

mod torn_tail {
    use super::*;

    /// Write `pristine[..cut]`, optionally zero-filled back to the full length,
    /// as segment 0 of a fresh shard.
    fn shard_with_torn_segment(pristine: &[u8], cut: usize, zero_fill: bool) -> Shard {
        let shard = Shard::new();
        let mut bytes = pristine[..cut].to_vec();
        if zero_fill {
            bytes.resize(pristine.len(), 0);
        }
        fs::write(shard.segment(0), bytes).expect("write torn segment");
        shard
    }

    #[test]
    fn a_last_record_torn_at_every_byte_offset_recovers_exactly_the_prefix() {
        let source = Shard::new();
        source.append(WalConfig::default(), (0..4).map(small).collect());
        let pristine = fs::read(source.segment(0)).expect("read segment");
        let last_start = (HEADER + 3 * rb()) as usize;
        assert_eq!(pristine.len(), last_start + rb() as usize);

        for zero_fill in [false, true] {
            for cut in last_start..pristine.len() {
                // The footer ends in reserved zero bytes: zero-filling a cut inside
                // them reproduces the pristine segment, which holds all four records.
                if zero_fill && pristine[cut..].iter().all(|b| *b == 0) {
                    let shard = shard_with_torn_segment(&pristine, cut, zero_fill);
                    let sinks = RoutedInMemorySinks::new();
                    let report = shard.recover_ok(&sinks);
                    assert_eq!(report.records_replayed, 4, "cut {cut}, restored footer");
                    assert_eq!(shard_lsns(&sinks), vec![1, 2, 3, 4], "cut {cut}");
                    continue;
                }
                let shard = shard_with_torn_segment(&pristine, cut, zero_fill);
                let sinks = RoutedInMemorySinks::new();
                let report = shard.recover_ok(&sinks);
                let case = format!("cut {cut}, zero_fill {zero_fill}");
                assert_eq!(report.records_replayed, 3, "{case}");
                assert_eq!(report.next_lsn, 4, "{case}");
                assert_eq!(report.tail, tail(0, last_start as u64), "{case}");
                assert_eq!(report.hole_discard, None, "{case}");
                assert_eq!(shard_lsns(&sinks), vec![1, 2, 3], "{case}");
            }
        }
    }

    #[test]
    fn a_commit_torn_at_every_byte_offset_discards_the_whole_transaction() {
        let records = numbered(
            vec![
                small(1),
                txn_begin(txn(4), 2),
                small(2),
                small(3),
                txn_commit(txn(4)),
            ],
            1,
        );
        let lens: Vec<u64> = records.iter().map(|r| r.encoded_len() as u64).collect();
        let source = Shard::new();
        source.write_segment(0, 1, records);
        let pristine = fs::read(source.segment(0)).expect("read segment");
        let commit_start = (HEADER + lens[..4].iter().sum::<u64>()) as usize;

        for cut in commit_start..pristine.len() {
            let shard = shard_with_torn_segment(&pristine, cut, false);
            let sinks = RoutedInMemorySinks::new();
            let report = shard.recover_ok(&sinks);
            assert_eq!(report.records_replayed, 1, "cut {cut}");
            assert_eq!(
                report.records_discarded, 3,
                "cut {cut}: begin and both members"
            );
            assert_eq!(report.next_lsn, 2, "cut {cut}");
            assert_eq!(report.tail, tail(0, HEADER + lens[0]), "cut {cut}");
            assert_eq!(shard_lsns(&sinks), vec![1], "cut {cut}");
        }

        let intact = Shard::new();
        fs::write(intact.segment(0), &pristine).expect("write intact segment");
        let sinks = RoutedInMemorySinks::new();
        assert_eq!(intact.recover_ok(&sinks).records_replayed, 5);
    }
}

// ---------------------------------------------------------------------------
// Where a checksum mismatch sits decides what recovery does.
// ---------------------------------------------------------------------------

mod checksum_position {
    use super::*;

    /// Offset of a body byte inside record `index` (0-based) of a segment of
    /// [`small`] records: past the 32-byte header and the 16-byte space id.
    fn body_byte(index: u64) -> u64 {
        HEADER + index * rb() + 32 + 16 + 3
    }

    #[test]
    fn a_checksum_mismatch_in_the_active_segments_last_record_is_a_clean_tail() {
        let shard = Shard::new();
        shard.append(WalConfig::default(), (0..4).map(small).collect());
        flip_byte(&shard.segment(0), body_byte(3));

        let sinks = RoutedInMemorySinks::new();
        let report = shard.recover_ok(&sinks);
        assert_eq!(report.records_replayed, 3);
        assert_eq!(report.next_lsn, 4);
        assert_eq!(report.tail, tail(0, HEADER + 3 * rb()));
        assert_eq!(report.hole_discard, None);

        let (_, lsns) = shard.reopen_and_append(&report, WalConfig::default(), vec![small(8)]);
        assert_eq!(lsns, vec![4], "the damaged record's LSN is reused");
        assert_eq!(file_len(&shard.segment(0)), HEADER + 4 * rb());
        let again = RoutedInMemorySinks::new();
        assert_eq!(shard.recover_ok(&again).records_replayed, 4);
    }

    #[test]
    fn a_checksum_mismatch_mid_active_segment_cuts_there_and_reports_the_survivors() {
        let shard = Shard::new();
        shard.append(WalConfig::default(), (0..6).map(small).collect());
        let segment = shard.segment(0);
        // The footer CRC of LSN 3.
        flip_byte(&segment, HEADER + 3 * rb() - 8);

        let sinks = RoutedInMemorySinks::new();
        let report = shard.recover_ok(&sinks);
        let hole_offset = HEADER + 2 * rb();
        assert_eq!(report.records_replayed, 2);
        assert_eq!(report.next_lsn, 3);
        assert_eq!(report.tail, tail(0, hole_offset));
        let discard = report.hole_discard.expect("the cut is reported");
        assert_eq!(discard.segment_seq, 0);
        assert_eq!(discard.hole_offset, hole_offset);
        assert_eq!(discard.first_discarded_lsn, 3);
        assert_eq!(discard.last_recognizable_lsn, Some(6));
        assert_eq!(discard.recognizable_record_count, 3);
        assert_eq!(discard.discarded_bytes, file_len(&segment) - hole_offset);
        assert_eq!(shard_lsns(&sinks), vec![1, 2]);
    }

    #[test]
    fn a_checksum_mismatch_in_the_last_record_of_a_rolled_segment_refuses_the_boot() {
        let shard = Shard::new();
        shard.append(tight(3), (0..5).map(small).collect());
        flip_byte(&shard.segment(0), body_byte(2));

        let sinks = RoutedInMemorySinks::new();
        match shard.recover(&sinks) {
            Err(RecoveryError::AcknowledgedDataBehindHole {
                segment_seq,
                offset,
                survivor_count,
                first_survivor_lsn,
                cause,
            }) => {
                assert_eq!(segment_seq, 0);
                assert_eq!(offset, HEADER + 2 * rb());
                assert_eq!(survivor_count, 0, "nothing follows it inside segment 0");
                assert_eq!(first_survivor_lsn, None);
                assert!(matches!(
                    cause,
                    DecodeFailure::Record(WalRecordError::CrcMismatch { .. })
                ));
            }
            other => panic!("expected AcknowledgedDataBehindHole, got {other:?}"),
        }
        assert_eq!(
            shard_lsns(&sinks),
            vec![1, 2],
            "the records before the damage were applied before the refusal"
        );
    }

    #[test]
    fn a_torn_last_record_of_a_rolled_segment_is_not_a_tail() {
        let shard = Shard::new();
        shard.append(tight(3), (0..5).map(small).collect());
        let segment = shard.segment(0);
        truncate(&segment, file_len(&segment) - 1);

        match shard.recover(&RoutedInMemorySinks::new()) {
            Err(RecoveryError::AcknowledgedDataBehindHole {
                segment_seq,
                offset,
                survivor_count,
                cause,
                ..
            }) => {
                assert_eq!(segment_seq, 0);
                assert_eq!(offset, HEADER + 2 * rb());
                assert_eq!(survivor_count, 0);
                assert_eq!(cause, DecodeFailure::Truncated);
            }
            other => panic!("expected AcknowledgedDataBehindHole, got {other:?}"),
        }
    }
}

// ---------------------------------------------------------------------------
// next_lsn and the durable point after each replay.
// ---------------------------------------------------------------------------

mod lsn_accounting {
    use super::*;

    #[test]
    fn next_lsn_and_the_durable_point_after_each_replay_of_a_chain() {
        let shard = Shard::new();
        let sinks = RoutedInMemorySinks::for_namespace(NS);
        shard.append(WalConfig::default(), (0..3).map(encode).collect());

        let a = shard.recover_ok(&sinks);
        assert_eq!(
            (a.records_replayed, a.records_skipped, a.next_lsn),
            (3, 0, 4)
        );
        assert_eq!(durable(&sinks), 0);

        let (opened_at, lsns) = shard.reopen_and_append(
            &a,
            WalConfig::default(),
            vec![encode(3), checkpoint_begin(1), checkpoint_end(1, 4)],
        );
        assert_eq!((opened_at, lsns), (4, vec![4, 5, 6]));

        let b = shard.recover_ok(&sinks);
        assert_eq!(
            (b.records_replayed, b.records_skipped, b.next_lsn),
            (6, 0, 7)
        );
        assert_eq!(durable(&sinks), 4);

        let c = shard.recover_ok(&sinks);
        assert_eq!(
            (c.records_replayed, c.records_skipped, c.next_lsn),
            (2, 4, 7)
        );

        let (opened_at, lsns) = shard.reopen_and_append(&c, WalConfig::default(), vec![encode(4)]);
        assert_eq!((opened_at, lsns), (7, vec![7]));
        let d = shard.recover_ok(&sinks);
        assert_eq!(
            (d.records_replayed, d.records_skipped, d.next_lsn),
            (3, 4, 8)
        );
        assert_eq!(tenant_lsns(&sinks), vec![1, 2, 3, 4, 7]);
    }

    #[test]
    fn a_log_trimmed_to_its_retained_suffix_resumes_where_it_ended() {
        let shard = Shard::new();
        shard.append(tight(3), (0..7).map(small).collect());
        let before = shard.segments();
        assert_eq!(before.len(), 3);
        fs::remove_file(shard.segment(0)).expect("retire segment 0");

        let covered = RoutedInMemorySinks::new();
        covered.set_durable_lsn(3);
        let report = shard.recover_ok(&covered);
        assert_eq!(report.records_replayed, 4);
        assert_eq!(report.records_skipped, 0);
        assert_eq!(report.next_lsn, 8);
        assert_eq!(report.tail, tail(2, HEADER + rb()));
        assert_eq!(shard_lsns(&covered), vec![4, 5, 6, 7]);

        let ahead = RoutedInMemorySinks::new();
        ahead.set_durable_lsn(5);
        let report_ahead = shard.recover_ok(&ahead);
        assert_eq!(report_ahead.records_skipped, 2);
        assert_eq!(report_ahead.records_replayed, 2);
        assert_eq!(report_ahead.next_lsn, 8);

        let behind = RoutedInMemorySinks::new();
        behind.set_durable_lsn(2);
        match shard.recover(&behind) {
            Err(RecoveryError::MissingReplayPrefix { expected, found }) => {
                assert_eq!((expected, found), (3, 4));
            }
            other => panic!("expected MissingReplayPrefix, got {other:?}"),
        }

        let dir = shard.wal_dir();
        let resume_at = report.tail.expect("tail");
        let expected_retained = before[1].file_size + before[2].file_size;
        let (retained, oldest, next) = on_executor(move || async move {
            let wal = Wal::open_existing(&dir, SHARD, 8, resume_at, tight(3))
                .await
                .expect("reopen trimmed WAL");
            let out = (
                wal.retained_bytes(),
                wal.oldest_available_lsn().expect("oldest LSN"),
                wal.append(small(9)).await.expect("append").raw(),
            );
            wal.shutdown().await.expect("shut down WAL");
            out
        });
        assert_eq!(retained, expected_retained);
        assert_eq!(oldest, 4);
        assert_eq!(next, 8);
    }

    #[test]
    fn a_log_trimmed_to_one_empty_segment_resumes_at_its_starting_lsn() {
        let shard = Shard::new();
        shard.write_segment(5, 10, Vec::new());

        let covered = RoutedInMemorySinks::new();
        covered.set_durable_lsn(9);
        let report = shard.recover_ok(&covered);
        assert_eq!(report.records_replayed, 0);
        assert_eq!(report.next_lsn, 10);
        assert_eq!(report.tail, tail(5, HEADER));

        let (opened_at, lsns) =
            shard.reopen_and_append(&report, WalConfig::default(), vec![small(1)]);
        assert_eq!((opened_at, lsns), (10, vec![10]));
        let again = RoutedInMemorySinks::new();
        again.set_durable_lsn(9);
        let after = shard.recover_ok(&again);
        assert_eq!((after.records_replayed, after.next_lsn), (1, 11));

        match shard.recover(&RoutedInMemorySinks::new()) {
            Err(RecoveryError::MissingReplayPrefix { expected, found }) => {
                assert_eq!((expected, found), (1, 10));
            }
            other => panic!("expected MissingReplayPrefix, got {other:?}"),
        }
    }
}

// ---------------------------------------------------------------------------
// Idempotence.
// ---------------------------------------------------------------------------

mod idempotence {
    use super::*;

    #[test]
    fn replaying_twice_into_the_same_stores_and_arena_leaves_the_same_state() {
        let shard = Shard::new();
        shard.append(WalConfig::default(), (0..6).map(encode).collect());

        let sinks = RoutedInMemorySinks::for_namespace(NS);
        let mut arena = shard.arena();
        let (first, first_alloc) =
            recover(&mut arena, &shard.wal_dir(), SHARD, &sinks).expect("first recovery");
        let first_rows = sinks.applied_everywhere();
        let first_slots: Vec<_> = (0..arena.capacity_slots())
            .map(|i| arena.slot(i).metadata)
            .collect();

        let (second, second_alloc) =
            recover(&mut arena, &shard.wal_dir(), SHARD, &sinks).expect("second recovery");
        let second_slots: Vec<_> = (0..arena.capacity_slots())
            .map(|i| arena.slot(i).metadata)
            .collect();

        assert_eq!(first, second);
        assert_eq!(first_rows, sinks.applied_everywhere());
        assert_eq!(first_slots, second_slots);
        assert_eq!(first_alloc.next_fresh(), second_alloc.next_fresh());
        assert_eq!(first_alloc.used_count(), 6);
        assert_eq!(second_alloc.used_count(), 6);
        for slot in 0..6 {
            assert!(arena.slot(slot).is_occupied(), "slot {slot}");
        }
        assert!(!arena.slot(6).is_occupied());
    }

    #[test]
    fn a_clean_reopen_without_writes_leaves_the_log_byte_identical() {
        let shard = Shard::new();
        shard.append(WalConfig::default(), (0..5).map(small).collect());
        let before = fs::read(shard.segment(0)).expect("read segment");

        let report = shard.recover_ok(&RoutedInMemorySinks::new());
        let (opened_at, _) = shard.reopen_and_append(&report, WalConfig::default(), Vec::new());
        assert_eq!(opened_at, 6);
        assert_eq!(fs::read(shard.segment(0)).expect("read segment"), before);
        assert_eq!(shard.recover_ok(&RoutedInMemorySinks::new()), report);
    }

    #[test]
    fn recovery_never_writes_the_log_so_a_torn_log_recovers_the_same_twice() {
        let shard = Shard::new();
        shard.append(WalConfig::default(), (0..4).map(small).collect());
        let segment = shard.segment(0);
        truncate(&segment, file_len(&segment) - 5);
        let torn = fs::read(&segment).expect("read segment");

        let first = shard.recover_ok(&RoutedInMemorySinks::new());
        let second = shard.recover_ok(&RoutedInMemorySinks::new());
        assert_eq!(first, second);
        assert_eq!(first.next_lsn, 4);
        assert_eq!(
            fs::read(&segment).expect("read segment"),
            torn,
            "only a reopen truncates"
        );
    }
}

// ---------------------------------------------------------------------------
// RecoveryReport counters.
// ---------------------------------------------------------------------------

mod counters {
    use super::*;

    fn recover_raw(records: Vec<WalRecord>, durable_lsn: u64) -> (RecoveryReport, Vec<u64>) {
        let shard = Shard::new();
        shard.write_segment(0, 1, numbered(records, 1));
        let sinks = RoutedInMemorySinks::new();
        sinks.set_durable_lsn(durable_lsn);
        let report = shard.recover_ok(&sinks);
        (report, shard_lsns(&sinks))
    }

    #[test]
    fn records_at_or_below_the_durable_point_are_skipped_and_the_rest_replayed() {
        let (report, applied) = recover_raw((0..6).map(small).collect(), 3);
        assert_eq!(report.records_skipped, 3);
        assert_eq!(report.records_replayed, 3);
        assert_eq!(report.next_lsn, 7);
        assert_eq!(applied, vec![4, 5, 6]);
    }

    #[test]
    fn a_committed_transaction_counts_its_begin_members_and_commit_as_replayed() {
        let (report, applied) = recover_raw(
            vec![txn_begin(txn(1), 2), small(2), small(3), txn_commit(txn(1))],
            0,
        );
        assert_eq!(report.records_replayed, 4);
        assert_eq!(report.records_discarded, 0);
        assert_eq!(report.next_lsn, 5);
        assert_eq!(applied, vec![1, 2, 3, 4]);
    }

    #[test]
    fn a_transaction_declaring_no_members_commits_empty() {
        let (report, applied) = recover_raw(vec![txn_begin(txn(1), 0), txn_commit(txn(1))], 0);
        assert_eq!(report.records_replayed, 2);
        assert_eq!(applied, vec![1, 2]);
    }

    #[test]
    fn an_aborted_transaction_discards_its_begin_and_members_and_counts_the_abort_nowhere() {
        let (report, applied) = recover_raw(
            vec![
                txn_begin(txn(1), 2),
                small(2),
                small(3),
                txn_abort(txn(1)),
                small(5),
            ],
            0,
        );
        assert_eq!(report.records_discarded, 3);
        assert_eq!(report.records_replayed, 1);
        assert_eq!(report.records_skipped, 0);
        assert_eq!(report.records_held, 0);
        assert_eq!(
            report.records_discarded + report.records_replayed,
            4,
            "five records read; the abort itself lands in no counter"
        );
        assert_eq!(report.next_lsn, 6);
        assert_eq!(applied, vec![5]);
    }

    #[test]
    fn a_second_begin_discards_only_the_dangling_transaction() {
        let (report, applied) = recover_raw(
            vec![
                txn_begin(txn(1), 1),
                small(2),
                txn_begin(txn(2), 1),
                small(4),
                txn_commit(txn(2)),
            ],
            0,
        );
        assert_eq!(report.records_discarded, 2);
        assert_eq!(report.records_replayed, 3);
        assert_eq!(report.next_lsn, 6);
        assert_eq!(applied, vec![3, 4, 5]);
    }

    #[test]
    fn a_commit_naming_another_transaction_is_buffered_as_a_member() {
        let shard = Shard::new();
        shard.write_segment(
            0,
            1,
            numbered(
                vec![txn_begin(txn(1), 2), txn_commit(txn(2)), txn_commit(txn(1))],
                1,
            ),
        );
        let sinks = RoutedInMemorySinks::new();
        let report = shard.recover_ok(&sinks);
        assert_eq!(report.records_replayed, 3);
        assert_eq!(report.records_discarded, 0);
        assert!(matches!(
            sinks.shard().applied().get(&2),
            Some(WalPayload::TxnCommit(TxnCommitPayload { txn_id })) if *txn_id == txn(2)
        ));
    }

    #[test]
    fn an_orphan_commit_outside_any_transaction_replays_as_a_shard_record() {
        let (report, applied) = recover_raw(vec![txn_commit(txn(9)), small(2)], 0);
        assert_eq!(report.records_replayed, 2);
        assert_eq!(report.records_discarded, 0);
        assert_eq!(applied, vec![1, 2]);
    }
}

// ---------------------------------------------------------------------------
// Preallocation.
// ---------------------------------------------------------------------------

mod preallocation {
    use super::*;

    #[test]
    fn records_written_past_the_reservation_recover_intact() {
        let shard = Shard::new();
        let big = 1usize << 20;
        shard.append(
            WalConfig::default(),
            (0..5).map(|tag| audit(big, tag)).collect(),
        );
        let len = file_len(&shard.segment(0));
        assert!(len > WAL_SEGMENT_PREALLOCATE_BYTES as u64);
        assert_eq!(len, HEADER + 5 * audit(big, 0).encoded_len() as u64);

        let sinks = RoutedInMemorySinks::new();
        let report = shard.recover_ok(&sinks);
        assert_eq!(report.records_replayed, 5);
        assert_eq!(report.tail, tail(0, len));
        for (lsn, payload) in sinks.shard().applied() {
            match payload {
                WalPayload::PhaseBody(record) => {
                    assert_eq!(record.body, vec![(lsn - 1) as u8; big], "LSN {lsn}");
                }
                other => panic!("LSN {lsn}: expected an audit body, got {other:?}"),
            }
        }
    }

    #[test]
    fn a_zero_filled_reservation_after_the_active_records_is_a_clean_end_that_reopen_trims() {
        let shard = Shard::new();
        shard.append(WalConfig::default(), (0..3).map(small).collect());
        let segment = shard.segment(0);
        let records_end = HEADER + 3 * rb();
        truncate(&segment, WAL_SEGMENT_PREALLOCATE_BYTES as u64);

        let report = shard.recover_ok(&RoutedInMemorySinks::new());
        assert_eq!(report.records_replayed, 3);
        assert_eq!(report.next_lsn, 4);
        assert_eq!(report.tail, tail(0, records_end));
        assert_eq!(report.hole_discard, None, "zeros are not a hole");

        let (_, lsns) = shard.reopen_and_append(&report, WalConfig::default(), vec![small(4)]);
        assert_eq!(lsns, vec![4]);
        assert_eq!(file_len(&segment), records_end + rb(), "the zeros are gone");
        assert_eq!(
            shard
                .recover_ok(&RoutedInMemorySinks::new())
                .records_replayed,
            4
        );
    }

    #[test]
    fn a_rolled_segment_padded_with_zeros_refuses_the_boot() {
        let shard = Shard::new();
        shard.append(tight(3), (0..4).map(small).collect());
        let segment = shard.segment(0);
        let records_end = file_len(&segment);
        truncate(&segment, records_end + HEADER);

        match shard.recover(&RoutedInMemorySinks::new()) {
            Err(RecoveryError::AcknowledgedDataBehindHole {
                segment_seq,
                offset,
                survivor_count,
                cause,
                ..
            }) => {
                assert_eq!(segment_seq, 0);
                assert_eq!(offset, records_end);
                assert_eq!(survivor_count, 0);
                assert_eq!(
                    cause,
                    DecodeFailure::Record(WalRecordError::UnknownRecordType(0))
                );
            }
            other => panic!("expected AcknowledgedDataBehindHole, got {other:?}"),
        }
    }
}
