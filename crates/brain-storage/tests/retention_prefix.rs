//! Retention deletes WAL segments in production. These tests prove that trimming
//! a prefix preserves exact replay and reopening, while a middle hole is refused,
//! protecting shards from a restart that cannot reopen their retained log.

use brain_storage::wal::{
    Lsn, SegmentInfo, Wal, WalReadError, WalReader, WalRecord, WalRecordKind, MAX_PAYLOAD,
    WAL_SEGMENT_HEADER_LEN,
};
use brain_storage::WAL_SEGMENT_SIZE_BYTES;
use std::fs;
use std::path::Path;

const SHARD_UUID: [u8; 16] = [7; 16];
const PAYLOAD_LEN: usize = MAX_PAYLOAD as usize / 16;

fn record(lsn: u64) -> WalRecord {
    // WalReader validates framing; payload interpretation belongs to recovery.
    let mut payload = vec![0xA5; PAYLOAD_LEN];
    payload[..8].copy_from_slice(&lsn.to_le_bytes());
    WalRecord {
        lsn: Lsn(lsn),
        kind: WalRecordKind::Encode,
        flags: 0,
        timestamp_ns: 1_700_000_000_000_000_000 + lsn,
        space_id_lo64: lsn,
        payload,
    }
}

fn write_records(wal_dir: &Path, count: u64) {
    let wal_dir = wal_dir.to_path_buf();
    glommio::LocalExecutorBuilder::default()
        .name("retention-prefix-wal")
        .spawn(move || async move {
            let wal = Wal::create(&wal_dir, SHARD_UUID).await.expect("create WAL");
            for lsn in 1..=count {
                let assigned = wal.append(record(lsn)).await.expect("append record");
                assert_eq!(assigned, Lsn(lsn));
            }
            wal.shutdown().await.expect("shut down WAL");
        })
        .expect("spawn Glommio executor")
        .join()
        .expect("join Glommio executor");
}

fn three_segments(wal_dir: &Path) -> (Vec<SegmentInfo>, u64) {
    let record_bytes = record(1).encoded_len();
    let records_per_segment = (WAL_SEGMENT_SIZE_BYTES - WAL_SEGMENT_HEADER_LEN) / record_bytes;
    assert!(records_per_segment > 0, "fixture record must fit a segment");
    // Wal::append rolls before a record would exceed the segment limit.
    let count = u64::try_from(2 * records_per_segment + 1).expect("record count fits u64");
    write_records(wal_dir, count);

    let reader = WalReader::open(wal_dir, SHARD_UUID).expect("open intact WAL");
    let mut segments = reader.segments().to_vec();
    segments.sort_by_key(|segment| segment.segment_seq);
    assert_eq!(segments.len(), 3, "fixture must roll three segments");
    for (index, segment) in segments.iter().enumerate() {
        assert_eq!(segment.segment_seq, index as u64);
        assert_eq!(
            segment.starting_lsn,
            (index * records_per_segment + 1) as u64
        );
        assert!(
            segment.file_size > WAL_SEGMENT_HEADER_LEN as u64,
            "each segment must contain records"
        );
    }
    (segments, count)
}

fn assert_records(mut reader: WalReader, first_lsn: u64, last_lsn: u64) {
    for lsn in first_lsn..=last_lsn {
        let actual = reader
            .next()
            .expect("every surviving record must be present")
            .expect("surviving record must decode without a gap or corruption");
        assert_eq!(actual, record(lsn), "record at LSN {lsn} must match");
    }
    assert!(reader.next().is_none(), "no extra records may be replayed");
}

#[test]
fn a_trimmed_prefix_reopens_and_replays_the_survivors() {
    let tmp = tempfile::tempdir().expect("create temporary WAL directory");
    let (segments, count) = three_segments(tmp.path());
    let deleted = &segments[0];
    let survivors = &segments[1..];
    assert!(survivors[0].starting_lsn > 1);
    fs::remove_file(&deleted.path).expect("delete lowest-sequence segment");

    let reader = WalReader::open(tmp.path(), SHARD_UUID)
        .expect("a prefix trim must reopen without SegmentSequenceGap");
    let actual_sequences: Vec<_> = reader.segments().iter().map(|s| s.segment_seq).collect();
    let expected_sequences: Vec<_> = survivors.iter().map(|s| s.segment_seq).collect();
    assert_eq!(actual_sequences, expected_sequences);
    assert_records(reader, survivors[0].starting_lsn, count);
}

#[test]
fn a_gap_in_the_middle_is_refused() {
    let tmp = tempfile::tempdir().expect("create temporary WAL directory");
    let (segments, _) = three_segments(tmp.path());
    let before = &segments[0];
    let middle = &segments[1];
    let after = &segments[2];
    assert_eq!(middle.segment_seq, before.segment_seq + 1);
    assert_eq!(after.segment_seq, middle.segment_seq + 1);
    fs::remove_file(&middle.path).expect("delete middle segment");

    match WalReader::open(tmp.path(), SHARD_UUID) {
        Err(WalReadError::SegmentSequenceGap { after: left, found }) => {
            assert_eq!(left, before.segment_seq);
            assert_eq!(found, after.segment_seq);
        }
        Err(other) => panic!("expected SegmentSequenceGap, got {other:?}"),
        Ok(_) => panic!("a middle segment hole must refuse to open"),
    }
}

#[test]
fn every_segment_trimmed_leaves_an_empty_log_that_opens() {
    let tmp = tempfile::tempdir().expect("create temporary WAL directory");
    let (segments, _) = three_segments(tmp.path());
    for segment in &segments {
        fs::remove_file(&segment.path).expect("delete segment by sequence");
    }

    let mut reader = WalReader::open(tmp.path(), SHARD_UUID).expect("empty WAL must reopen");
    assert!(reader.segments().is_empty(), "no segments may survive");
    assert!(
        reader.next().is_none(),
        "empty WAL must return zero records"
    );
}
