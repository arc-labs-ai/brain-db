//! Checkpoint completion establishes the recovery target.
//!
//! `record_checkpoint_end` commits the checkpoint row and then advances the
//! durable point reported by `MetadataSink::durable_lsn`. The row is committed
//! before that point moves, so a caller that retires WAL segments at or below
//! the reported point does so only once recovery would already resume above
//! them.
//!
//! Both WAL replay and the live checkpoint path call it, so a checkpoint taken
//! while the shard runs establishes the same recovery target a replayed one
//! does.
//!
//! `CheckpointBegin` carries no persistent state: the dispatcher hands it to
//! `note_checkpoint_begin`, which holds the start time until the matching
//! `END` stamps it into the row.

use brain_storage::recovery::MetadataSinkError;
use brain_storage::wal::payload::CheckpointEndPayload;
use redb::ReadableTable;

use crate::checkpoint_progress::CheckpointState;
use crate::db::MetadataDb;
use crate::tables::checkpoint::{CheckpointMeta, CHECKPOINTS_TABLE};

use super::transient;

impl MetadataDb {
    /// The largest recorded checkpoint ID, used to allocate a fresh ID on boot.
    pub fn last_checkpoint_id(&self) -> Result<Option<u64>, MetadataSinkError> {
        let read = self.read_txn().map_err(transient)?;
        let table = read.open_table(CHECKPOINTS_TABLE).map_err(transient)?;
        let last = table.last().map_err(transient)?;
        Ok(last.map(|(key, _)| key.value()))
    }

    /// Note the start of a checkpoint so the matching
    /// [`Self::record_checkpoint_end`] can stamp its row with the real
    /// start time.
    pub fn note_checkpoint_begin(&self, checkpoint_id: u64, started_at_unix_nanos: u64) {
        self.checkpoints()
            .note_begin(checkpoint_id, started_at_unix_nanos);
    }

    /// Record a completed checkpoint: write its row, then advance the durable
    /// point [`MetadataSink::durable_lsn`](brain_storage::recovery::MetadataSink::durable_lsn)
    /// reports.
    ///
    /// The row is committed before the point moves, so the point a caller
    /// reads is always one a restart reconstructs from metadata alone. A
    /// caller retiring WAL segments at or below it therefore removes only
    /// records recovery no longer replays.
    ///
    /// The durable point never moves backwards, whatever order checkpoint ids
    /// arrive in.
    pub fn record_checkpoint_end(
        &self,
        lsn: u64,
        timestamp_ns: u64,
        p: &CheckpointEndPayload,
    ) -> Result<(), MetadataSinkError> {
        // A checkpoint whose BEGIN this process never saw is stamped with a
        // zero start time; the row is read for its durable point.
        let started_at = self.checkpoints().take_started_at(p.checkpoint_id);

        let wtxn = self.db().begin_write().map_err(transient)?;
        {
            let meta = CheckpointMeta::new(
                p.checkpoint_id,
                p.durable_lsn,
                p.arena_capacity,
                started_at,
                timestamp_ns,
            );
            {
                let mut t = wtxn.open_table(CHECKPOINTS_TABLE).map_err(transient)?;
                t.insert(&p.checkpoint_id, &meta).map_err(transient)?;
                let mut highest_id = p.checkpoint_id;
                let mut durable = (p.durable_lsn, p.checkpoint_id);
                for row in t.iter().map_err(transient)? {
                    let (key, value) = row.map_err(transient)?;
                    let id = key.value();
                    highest_id = highest_id.max(id);
                    durable = durable.max((value.value().durable_lsn, id));
                }
                t.retain(|id, _| id == highest_id || id == durable.1)
                    .map_err(transient)?;
            }
            self.bump_next_lsn_in_txn(&wtxn, lsn)?;
        }
        wtxn.commit().map_err(transient)?;

        // The reported point only ever rises, so a checkpoint recorded out of
        // order cannot lower the LSN retention is allowed to retire through.
        self.checkpoints().advance(p.durable_lsn);
        Ok(())
    }
}

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use brain_storage::recovery::MetadataSink;
    use redb::ReadableTableMetadata;

    const TS: u64 = 1_700_000_000_000_000_000;

    fn end(id: u64, durable_lsn: u64) -> CheckpointEndPayload {
        CheckpointEndPayload {
            checkpoint_id: id,
            durable_lsn,
            arena_capacity: 1024,
        }
    }

    #[test]
    fn last_checkpoint_id_is_the_highest_recorded_key_after_reopen() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("metadata.redb");
        {
            let db = MetadataDb::open(&path).unwrap();
            assert_eq!(db.last_checkpoint_id().unwrap(), None);
            // Record the larger ID first and the smaller ID at a later WAL position.
            db.record_checkpoint_end(11, TS, &end(8, 10)).unwrap();
            db.record_checkpoint_end(12, TS, &end(3, 11)).unwrap();
        }
        let db = MetadataDb::open(&path).unwrap();
        assert_eq!(db.last_checkpoint_id().unwrap(), Some(8));
    }

    #[test]
    fn the_checkpoint_table_keeps_only_the_rows_recovery_and_id_allocation_read() {
        use brain_storage::layout::METADATA_DB_FILE;

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(METADATA_DB_FILE);
        let db = MetadataDb::open(&path).unwrap();
        // Every pair interleaves the high and low ends of the ID range.
        // Use a full u8 range of pairs to exercise repeated pruning.
        let pairs = u64::from(u8::MAX) + 1;
        let highest_id = pairs * 2;
        for offset in 0..pairs {
            // The lower ID advances durability. The next high ID ties its LSN.
            let lsn = offset * 2 + 1;
            for (lsn, id, durable) in [
                (lsn, highest_id - offset, offset),
                (lsn + 1, offset + 1, offset + 1),
            ] {
                db.record_checkpoint_end(lsn, TS, &end(id, durable))
                    .unwrap();
                let read = db.read_txn().unwrap();
                let table = read.open_table(CHECKPOINTS_TABLE).unwrap();
                // One row for each of the two independent readers.
                assert!(table.len().unwrap() <= 2);
            }
        }
        assert_eq!(db.last_checkpoint_id().unwrap(), Some(highest_id));
        assert_eq!(db.durable_lsn(), pairs);
        drop(db);

        let db = MetadataDb::open(&path).unwrap();
        assert_eq!(db.last_checkpoint_id().unwrap(), Some(highest_id));
        assert_eq!(db.durable_lsn(), pairs);
    }

    #[test]
    fn record_checkpoint_end_advances_durable_lsn_without_replay() {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("metadata.redb")).unwrap();
        assert_eq!(db.durable_lsn(), 0);
        db.record_checkpoint_end(11, TS, &end(1, 100)).unwrap();
        assert_eq!(db.durable_lsn(), 100);
    }

    #[test]
    fn recorded_checkpoint_survives_reopen() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("metadata.redb");
        {
            let db = MetadataDb::open(&path).unwrap();
            db.record_checkpoint_end(11, TS, &end(1, 100)).unwrap();
        }
        assert_eq!(MetadataDb::open(&path).unwrap().durable_lsn(), 100);
    }

    #[test]
    fn durable_point_never_regresses_across_reopen() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("metadata.redb");
        {
            let db = MetadataDb::open(&path).unwrap();
            db.record_checkpoint_end(5, TS, &end(5, 500)).unwrap();
            db.record_checkpoint_end(6, TS + 1, &end(1, 900)).unwrap();
        }
        assert_eq!(MetadataDb::open(&path).unwrap().durable_lsn(), 900);
    }

    #[test]
    fn a_later_checkpoint_cannot_lower_the_reported_point() {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("metadata.redb")).unwrap();
        db.record_checkpoint_end(11, TS, &end(1, 900)).unwrap();
        db.record_checkpoint_end(12, TS + 1, &end(2, 500)).unwrap();
        assert_eq!(db.durable_lsn(), 900);
    }

    #[test]
    fn note_checkpoint_begin_pairs_started_at() {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("metadata.redb")).unwrap();
        db.note_checkpoint_begin(7, TS);
        db.record_checkpoint_end(2, TS + 5_000, &end(7, 100))
            .unwrap();
        let rtxn = db.read_txn().unwrap();
        let table = rtxn.open_table(CHECKPOINTS_TABLE).unwrap();
        let row = table.get(&7).unwrap().unwrap().value();
        assert_eq!(row.started_at_unix_nanos, TS);
        assert_eq!(row.completed_at_unix_nanos, TS + 5_000);
    }
}
