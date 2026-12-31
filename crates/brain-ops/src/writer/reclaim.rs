//! WAL-first grace-expiry reclamation and exclusion against Restore/Forget.

use redb::ReadableTable;
use std::collections::HashSet;
use std::sync::Arc;

use brain_core::MemoryId;
use brain_metadata::tables::memory::{restore_deadline, MEMORIES_TABLE};
use brain_metadata::tables::slot_version::SLOT_VERSIONS_TABLE;
use brain_planner::WriterError;
use brain_storage::wal::payload::{ReclaimPayload, WalPayload};
use brain_storage::wal::record::{Lsn, WalRecord};
use parking_lot::Mutex;

use super::RealWriterHandle;

/// A logical reservation, not a mutex guard. From the start of WAL append,
/// reclaim excludes Restore until durable apply completes or restart recovers
/// the decision. A submitted job owns the reservation through apply.
pub struct MemoryLifecycleReservation {
    reserved: Arc<Mutex<HashSet<MemoryId>>>,
    ids: Vec<MemoryId>,
    release_on_drop: bool,
}

impl Drop for MemoryLifecycleReservation {
    fn drop(&mut self) {
        if self.release_on_drop {
            let mut reserved = self.reserved.lock();
            for id in &self.ids {
                reserved.remove(id);
            }
        }
    }
}

impl RealWriterHandle {
    pub fn reserve_memory_lifecycle(
        &self,
        ids: impl Iterator<Item = MemoryId>,
    ) -> Result<MemoryLifecycleReservation, WriterError> {
        let ids: Vec<_> = ids.collect();
        let mut reserved = self.memory_lifecycle.lock();
        if ids.iter().any(|id| reserved.contains(id)) {
            return Err(WriterError::Conflict(
                "memory lifecycle operation pending; retry after completion or recovery".into(),
            ));
        }
        reserved.extend(ids.iter().copied());
        Ok(MemoryLifecycleReservation {
            reserved: Arc::clone(&self.memory_lifecycle),
            ids,
            release_on_drop: true,
        })
    }

    /// Reclaim an eligible tombstone after its decision is WAL-durable.
    ///
    /// `at_unix_nanos` is the worker's decision time for evidence confidence and
    /// statement tombstones, persisted unchanged in the WAL payload.
    /// Returns false when absent, restored, within grace, exhausted, or busy.
    /// The production WAL drain reserves the LSN before returning it. Failed
    /// apply leaves that reservation outstanding so checkpoints cannot erase
    /// the decision; recovery completes it on restart. Writers without a WAL
    /// sink retain the same in-process fixture behavior as `submit`.
    pub async fn reclaim_memory(
        &self,
        id: MemoryId,
        grace_nanos: u64,
        at_unix_nanos: u64,
    ) -> Result<bool, WriterError> {
        let mut reservation = match self.reserve_memory_lifecycle(std::iter::once(id)) {
            Ok(reservation) => reservation,
            Err(WriterError::Conflict(_)) => return Ok(false),
            Err(error) => return Err(error),
        };
        let metadata = self
            .store_for(id.namespace())
            .map_err(|e| WriterError::Internal(format!("reclaim namespace: {e}")))?;
        let decision = {
            let txn = metadata.read_txn().map_err(internal)?;
            let memories = txn.open_table(MEMORIES_TABLE).map_err(internal)?;
            let Some(row) = memories.get(id.to_be_bytes()).map_err(internal)? else {
                return Ok(false);
            };
            let row = row.value();
            if !row
                .tombstoned_at_unix_nanos
                .is_some_and(|ts| at_unix_nanos >= restore_deadline(ts, grace_nanos))
            {
                return Ok(false);
            }
            let versions = txn.open_table(SLOT_VERSIONS_TABLE).map_err(internal)?;
            let current = versions
                .get(id.slot())
                .map_err(internal)?
                .map_or(0, |v| v.value());
            let Some(new_version) = current.max(id.version()).checked_add(1) else {
                return Ok(false);
            };
            (
                ReclaimPayload {
                    memory_id: id,
                    slot_id: id.slot(),
                    old_version: id.version(),
                    new_version,
                    at_unix_nanos,
                },
                row.space_id_bytes,
            )
        };
        let (payload, space) = decision;
        payload.validate().map_err(internal)?;
        let lsn = if let Some(sink) = self.wal_sink_ref() {
            // From this point cancellation or apply failure requires replay.
            reservation.release_on_drop = false;
            let record = WalRecord::from_typed(
                Lsn(0),
                0,
                payload.at_unix_nanos,
                u64::from_be_bytes(space[8..].try_into().expect("space low half is 8 bytes")),
                &WalPayload::Reclaim(payload),
            );
            sink.append(record).await.map_err(|error| match error {
                super::WalSinkError::StorageFaulted { detail } => {
                    WriterError::StorageFaulted { detail }
                }
                other => internal(other),
            })?
        } else {
            Lsn(0)
        };
        let watermark = self.redb_committed_watermark().clone();
        let apply = move || {
            metadata
                .apply_reclaim(lsn.raw(), &payload)
                .map_err(internal)?;
            if lsn != Lsn(0) {
                watermark.commit(lsn.raw(), lsn.raw());
            }
            reservation.release_on_drop = true;
            drop(reservation);
            Ok(true)
        };
        self.hype_cleanup().run(apply).await.map_err(internal)?
    }
}

fn internal(error: impl std::fmt::Display) -> WriterError {
    WriterError::Internal(format!("reclaim: {error}"))
}

#[cfg(test)]
mod tests {
    //! Exercise the WAL barrier, lifecycle races, interrupted apply and replay.
    use super::*;
    use crate::writer::{channel_wal_sink, FailingWalSink, RecordingWalSink};
    use brain_core::{MemoryKind, NamespaceId, SessionId, SpaceId, TrustTier};
    use brain_metadata::space_stats::{record_transition, StatsBudget, StatsImage};
    use brain_metadata::{tables::memory::MemoryMetadata, MetadataDb};
    use brain_storage::recovery::MetadataSink;
    use brain_storage::wal::payload::{ForgetMode, ForgetPayload, ForgetReason};
    use redb::ReadableTable;
    use std::sync::Arc;
    use std::time::Duration;

    use futures_lite::future::poll_once;
    use tokio::time::timeout;

    const WAIT: Duration = Duration::from_secs(5);
    const FIXTURE_REVISION: u64 = 1;

    fn writer(dir: &tempfile::TempDir) -> RealWriterHandle {
        let db = MetadataDb::open(dir.path().join("metadata.redb")).unwrap();
        let aids = brain_metadata::AidsCache::open_beside(db.path()).unwrap();
        let db = Arc::new(db.with_aids(Arc::new(aids)));
        let (_, hnsw) = brain_index::SharedHnsw::new(brain_index::IndexParams::default()).unwrap();
        RealWriterHandle::for_tests(db, hnsw)
    }

    fn seed(writer: &RealWriterHandle, id: MemoryId) -> brain_planner::SharedMetadataDb {
        seed_row(writer, id, Some(10))
    }

    fn seed_row(
        writer: &RealWriterHandle,
        id: MemoryId,
        forgotten_at: Option<u64>,
    ) -> brain_planner::SharedMetadataDb {
        let db = writer.store_for(id.namespace()).unwrap();
        let mut row = MemoryMetadata::new_active(
            id,
            id.namespace(),
            SpaceId::NIL,
            SessionId(0),
            id.slot(),
            id.version(),
            None,
            TrustTier::Observed,
            MemoryKind::Episodic,
            [0xAB; 16],
            0.5,
            0,
            1,
        );
        if let Some(forgotten_at) = forgotten_at {
            row.flags = 0;
            row.tombstoned_at_unix_nanos = Some(forgotten_at);
        }
        let txn = db.write_txn().unwrap();
        txn.open_table(MEMORIES_TABLE)
            .unwrap()
            .insert(id.to_be_bytes(), &row)
            .unwrap();
        record_transition(
            &txn,
            &StatsBudget::PER_SPACE,
            None,
            Some(StatsImage::of(&row)),
        )
        .unwrap();
        txn.commit().unwrap();
        db
    }

    fn exists(db: &MetadataDb, id: MemoryId) -> bool {
        db.read_txn()
            .unwrap()
            .open_table(MEMORIES_TABLE)
            .unwrap()
            .get(id.to_be_bytes())
            .unwrap()
            .is_some()
    }

    fn seed_aid(db: &MetadataDb, id: MemoryId) {
        let txn = db.aids().unwrap().write_txn().unwrap();
        brain_metadata::hype_vector_put(
            &txn,
            id,
            FIXTURE_REVISION,
            0,
            &[0.5; brain_embed::VECTOR_DIM],
        )
        .unwrap();
        txn.commit().unwrap();
    }

    fn aid_exists(db: &MetadataDb, id: MemoryId) -> bool {
        let txn = db.aids().unwrap().read_txn().unwrap();
        brain_metadata::hype_has_vectors(&txn, id, FIXTURE_REVISION).unwrap()
    }

    #[tokio::test]
    async fn reclaim_waits_for_durability_and_holds_its_lifecycle_reservation() {
        let dir = tempfile::tempdir().unwrap();
        let (sink, drain) = channel_wal_sink();
        let writer = writer(&dir).with_wal_sink(sink);
        let id = MemoryId::pack(NamespaceId::SYSTEM.raw(), 7, 3);
        let db = seed(&writer, id);
        seed_aid(&db, id);
        let fence = timeout(WAIT, writer.hype_cleanup().restore_fence())
            .await
            .expect("acquire cleanup fence");
        let mut reclaim = Box::pin(writer.reclaim_memory(id, 10, 30));
        assert!(poll_once(&mut reclaim).await.is_none());
        let barrier = async {
            let msg = drain.recv_async().await.unwrap();
            assert!(exists(&db, id), "teardown must wait for the WAL reply");
            assert!(matches!(
                writer.reserve_memory_lifecycle(std::iter::once(id)),
                Err(WriterError::Conflict(_))
            ));
            let payload = WalPayload::decode(msg.records[0].kind, &msg.records[0].payload).unwrap();
            assert!(
                matches!(payload, WalPayload::Reclaim(p) if p.memory_id == id && p.at_unix_nanos == 30)
            );
            assert_eq!(msg.records[0].timestamp_ns, 30);
            writer.redb_committed_watermark().reserve(1, 1);
            writer.redb_committed_watermark().reserve(2, 2);
            writer.redb_committed_watermark().commit(2, 2);
            assert_eq!(writer.redb_committed_watermark().load(), 0);
            msg.reply
                .send(Ok(vec![brain_storage::wal::DurableLsn::fixture(Lsn(1))]))
                .unwrap();
        };
        timeout(WAIT, barrier).await.expect("WAL barrier");
        assert!(poll_once(&mut reclaim).await.is_none());
        assert!(exists(&db, id));
        assert!(aid_exists(&db, id));
        assert_eq!(writer.redb_committed_watermark().load(), 0);
        assert!(matches!(
            writer.reserve_memory_lifecycle(std::iter::once(id)),
            Err(WriterError::Conflict(_))
        ));
        drop(fence);
        assert!(timeout(WAIT, reclaim).await.unwrap().unwrap());
        assert!(!exists(&db, id));
        assert!(!aid_exists(&db, id));
        assert_eq!(writer.redb_committed_watermark().load(), 2);
        assert!(!timeout(WAIT, writer.reclaim_memory(id, 10, 30))
            .await
            .unwrap()
            .unwrap());
    }

    #[tokio::test]
    async fn failed_wal_append_preserves_the_entire_memory_and_retirement() {
        let dir = tempfile::tempdir().unwrap();
        let writer = writer(&dir).with_wal_sink(Arc::new(FailingWalSink::new("disk failure")));
        let id = MemoryId::pack(0, 9, 1);
        let db = seed(&writer, id);
        assert!(writer.reclaim_memory(id, 10, 30).await.is_err());
        assert!(exists(&db, id));
        let txn = db.read_txn().unwrap();
        assert!(txn
            .open_table(SLOT_VERSIONS_TABLE)
            .unwrap()
            .get(id.slot())
            .unwrap()
            .is_none());
    }

    #[tokio::test]
    async fn memories_reclaim_uses_shared_deadline() {
        let dir = tempfile::tempdir().unwrap();
        let sink = Arc::new(RecordingWalSink::new());
        let writer = writer(&dir).with_wal_sink(sink.clone());
        let id = MemoryId::pack(0, 9, 1);
        let db = seed(&writer, id);
        let absent = MemoryId::pack(0, 10, 1);

        assert!(!writer.reclaim_memory(absent, 0, 30).await.unwrap());
        assert!(!writer.reclaim_memory(id, 20, 29).await.unwrap());
        assert!(exists(&db, id));
        assert!(sink.is_empty());

        assert!(writer.reclaim_memory(id, 20, 30).await.unwrap());
        assert!(!exists(&db, id));
        assert_eq!(sink.appended().len(), 1);
    }

    #[tokio::test]
    async fn reclaim_does_not_log_ineligible_or_exhausted_memories() {
        let dir = tempfile::tempdir().unwrap();
        let sink = Arc::new(RecordingWalSink::new());
        let writer = writer(&dir).with_wal_sink(sink.clone());
        let id = MemoryId::pack(0, 9, 1);
        seed(&writer, id);
        assert!(!writer.reclaim_memory(id, 21, 30).await.unwrap());
        let exhausted = MemoryId::pack(0, 10, u32::MAX);
        seed(&writer, exhausted);
        assert!(!writer.reclaim_memory(exhausted, 10, 30).await.unwrap());
        assert!(sink.is_empty());
    }

    #[tokio::test]
    async fn owner_forget_sets_reclaim_eligibility_without_resurrection() {
        let dir = tempfile::tempdir().unwrap();
        let writer = writer(&dir);
        let id = MemoryId::pack(0, 11, 1);
        let db = seed_row(&writer, id, None);
        let payload = ForgetPayload {
            memory_id: id,
            request_id: brain_core::RequestId::new(),
            namespace_id: id.namespace(),
            space_id: SpaceId::NIL,
            mode: ForgetMode::Soft,
            reason: ForgetReason::ClientRequest,
        };

        assert!(!writer.reclaim_memory(id, 20, 29).await.unwrap());
        let txn = db.write_txn().unwrap();
        let prior = db.forget_memory_in_txn(&txn, 0, 10, &payload).unwrap();
        assert_eq!(prior, brain_metadata::SpaceMemoryState::Active);
        txn.commit().unwrap();

        assert!(!writer.reclaim_memory(id, 20, 29).await.unwrap());
        let read = db.read_txn().unwrap();
        let memories = read.open_table(MEMORIES_TABLE).unwrap();
        let row = memories.get(id.to_be_bytes()).unwrap().unwrap().value();
        assert_eq!(row.flags & brain_metadata::tables::memory::flags::ACTIVE, 0);
        drop(memories);
        drop(read);
        assert!(writer.reclaim_memory(id, 20, 30).await.unwrap());
        assert!(!exists(&db, id));
        assert!(!writer.reclaim_memory(id, 20, 30).await.unwrap());
    }

    #[tokio::test]
    async fn a_worker_decision_replays_after_crash_and_duplicate_replay_keeps_the_version() {
        let dir = tempfile::tempdir().unwrap();
        let sink = Arc::new(RecordingWalSink::new());
        let writer = writer(&dir).with_wal_sink(sink.clone());
        let id = MemoryId::pack(0, 12, 7);
        let db = seed(&writer, id);
        // An older snapshot still has the pre-reclaim row.
        let restore_dir = tempfile::tempdir().unwrap();
        let restored_writer = self::writer(&restore_dir);
        let restored = seed(&restored_writer, id);
        assert!(writer.reclaim_memory(id, 10, 30).await.unwrap());
        assert!(!exists(&db, id));
        let record = &sink.appended()[0];
        let payload = WalPayload::decode(record.kind, &record.payload).unwrap();
        restored
            .apply(record.lsn.raw(), record.timestamp_ns, &payload)
            .unwrap();
        restored
            .apply(record.lsn.raw(), record.timestamp_ns, &payload)
            .unwrap();
        assert!(!exists(&restored, id));
        assert_eq!(
            restored
                .read_txn()
                .unwrap()
                .open_table(SLOT_VERSIONS_TABLE)
                .unwrap()
                .get(id.slot())
                .unwrap()
                .unwrap()
                .value(),
            8
        );
    }

    #[tokio::test]
    async fn cancellation_after_append_keeps_the_memory_excluded_until_recovery() {
        let dir = tempfile::tempdir().unwrap();
        let (sink, drain) = channel_wal_sink();
        let writer = writer(&dir).with_wal_sink(sink);
        let id = MemoryId::pack(0, 15, 1);
        let db = seed(&writer, id);
        let mut future = Box::pin(writer.reclaim_memory(id, 10, 30));
        assert!(futures_lite::future::poll_once(&mut future).await.is_none());
        let msg = drain.recv_async().await.unwrap();
        writer.redb_committed_watermark().reserve(1, 1);
        drop(future);
        assert!(exists(&db, id));
        assert!(msg
            .reply
            .send(Ok(vec![brain_storage::wal::DurableLsn::fixture(Lsn(1))]))
            .is_err());
        assert!(writer
            .reserve_memory_lifecycle(std::iter::once(id))
            .is_err());
        assert_eq!(writer.redb_committed_watermark().load(), 0);
        let payload = WalPayload::decode(msg.records[0].kind, &msg.records[0].payload).unwrap();
        db.apply(1, 30, &payload).unwrap();
        assert!(!exists(&db, id));
    }

    #[tokio::test]
    async fn cancelled_reclaim_after_job_submission_completes_durable_apply() {
        let dir = tempfile::tempdir().unwrap();
        let (sink, drain) = channel_wal_sink();
        let writer = writer(&dir).with_wal_sink(sink);
        let id = MemoryId::pack(0, 17, 1);
        let db = seed(&writer, id);
        seed_aid(&db, id);

        let (ready, held) = tokio::sync::oneshot::channel();
        let (release, released) = std::sync::mpsc::channel();
        let thread_db = Arc::clone(&db);
        let span = tracing::Span::current();
        let holder = std::thread::spawn(move || {
            span.in_scope(|| {
                let txn = thread_db.aids().unwrap().write_txn().unwrap();
                ready.send(()).unwrap();
                released.recv_timeout(WAIT + WAIT).unwrap();
                drop(txn);
            });
        });
        timeout(WAIT, held)
            .await
            .expect("aid lock deadline")
            .unwrap();

        let mut reclaim = Box::pin(writer.reclaim_memory(id, 10, 30));
        assert!(poll_once(&mut reclaim).await.is_none());
        let msg = timeout(WAIT, drain.recv_async()).await.unwrap().unwrap();
        writer.redb_committed_watermark().reserve(1, 1);
        msg.reply
            .send(Ok(vec![brain_storage::wal::DurableLsn::fixture(Lsn(1))]))
            .unwrap();
        assert!(poll_once(&mut reclaim).await.is_none());
        // Metadata commit signals worker progress (brain-metadata/src/recovery/reclaim.rs:101).
        timeout(WAIT, async {
            while exists(&db, id) {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .expect("worker commits metadata while the aid writer is held");
        assert!(aid_exists(&db, id));
        assert_eq!(writer.redb_committed_watermark().load(), 0);
        drop(reclaim);
        assert!(writer
            .reserve_memory_lifecycle(std::iter::once(id))
            .is_err());

        release.send(()).unwrap();
        let _fence = timeout(WAIT, writer.hype_cleanup().restore_fence())
            .await
            .expect("submitted job finishes after cancellation");
        holder.join().unwrap();
        assert!(!aid_exists(&db, id));
        assert_eq!(writer.redb_committed_watermark().load(), 1);
        assert!(writer.reserve_memory_lifecycle(std::iter::once(id)).is_ok());
    }

    #[tokio::test]
    async fn apply_failure_after_durability_blocks_checkpoint_until_recovery() {
        let dir = tempfile::tempdir().unwrap();
        let (sink, drain) = channel_wal_sink();
        let writer = writer(&dir).with_wal_sink(sink);
        let id = MemoryId::pack(0, 19, 1);
        let db = seed(&writer, id);
        seed_aid(&db, id);
        // Inject an apply failure late in the primary transaction, after the
        // code has attempted row deletion, by damaging the text table schema.
        let wrong_texts = redb::TableDefinition::<u64, u64>::new("texts");
        {
            let txn = db.write_txn().unwrap();
            txn.delete_table(brain_metadata::tables::text::TEXTS_TABLE)
                .unwrap();
            txn.open_table(wrong_texts).unwrap().insert(1, 1).unwrap();
            txn.commit().unwrap();
        }
        let barrier = async {
            let msg = drain.recv_async().await.unwrap();
            writer.redb_committed_watermark().reserve(1, 1);
            msg.reply
                .send(Ok(vec![brain_storage::wal::DurableLsn::fixture(Lsn(1))]))
                .unwrap();
            WalPayload::decode(msg.records[0].kind, &msg.records[0].payload).unwrap()
        };
        let (result, payload) = timeout(
            WAIT,
            futures_lite::future::zip(writer.reclaim_memory(id, 10, 30), barrier),
        )
        .await
        .expect("failed apply completes");
        assert!(matches!(result, Err(WriterError::Internal(_))));
        assert_eq!(writer.redb_committed_watermark().load(), 0);
        assert!(aid_exists(&db, id));
        assert!(
            exists(&db, id),
            "primary transaction must roll back all deletions"
        );
        writer.redb_committed_watermark().reserve(2, 2);
        writer.redb_committed_watermark().commit(2, 2);
        assert_eq!(writer.redb_committed_watermark().load(), 0);
        assert!(writer
            .reserve_memory_lifecycle(std::iter::once(id))
            .is_err());
        // Repair the injected schema failure and replay the already durable
        // decision, as recovery would do after restart.
        {
            let txn = db.write_txn().unwrap();
            txn.delete_table(wrong_texts).unwrap();
            txn.open_table(brain_metadata::tables::text::TEXTS_TABLE)
                .unwrap();
            txn.commit().unwrap();
        }
        db.apply(1, 30, &payload).unwrap();
        assert!(!exists(&db, id));
        assert!(!aid_exists(&db, id));
    }
}
