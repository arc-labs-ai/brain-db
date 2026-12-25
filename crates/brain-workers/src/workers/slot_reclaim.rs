//! Slot reclamation worker.
//!
//! Scans for memories at or beyond their restore deadline and reclaims them:
//! delete the MEMORIES row, adjacent edges, plaintext (TEXTS), and the
//! write-artifact bundle (embedding
//! vector + derived graph) that a soft FORGET deferred to grace expiry —
//! one wtxn per memory keeps lock duration small. The shard writer appends
//! Reclaim before deletion and shares the teardown with WAL recovery.
//!
//! The reclaimed memory also leaves its space's membership index, so no
//! index entry outlives the row it addresses: a tombstone keeps a memory
//! inside the space it belongs to, and reclamation is where the space stops
//! holding it.
//!
//! After sweeping namespace stores, each cycle visits active space placements
//! through `SpaceReclaimOwner`. Each space's owner logs and applies reclamation.
//! The placement pass uses the cycle's decision instant for expiry and
//! `batch_size` as its row budget. If a space reclaim fails, the cycle returns
//! the error and the next cycle resumes at the following space.
//!
//! ## v1 deviations (documented)
//!
//! - **No free-list push.** Slots are assigned from a persisted monotonic
//!   cursor and are never recycled. Arena metadata is updated by replay.
//! - **The vacated slot is retired, not freed.** Reclamation records the
//!   slot's next version in SLOT_VERSIONS, in the same transaction that
//!   removes the memory row. That row is what forces a version above the one
//!   just reclaimed if the slot is ever minted again; without it the next
//!   ENCODE at that slot is handed the exact `MemoryId` of the reclaimed
//!   memory, and the references reclamation deliberately leaves behind —
//!   dangling forward edges, the tombstoned HNSW node, any id a client still
//!   holds — resolve to a different memory.
//!
//!   The retirement lands in the store the memory row left, which is the
//!   store the id minter reads. One store holds both halves because the two
//!   must commit together: a removal without its retirement frees the
//!   identifier for re-issue.
//! - **Adjacent edges only.**: we delete `EDGES_OUT` where
//!   `source = id` and `EDGES_IN` where `target = id`. Other-direction
//!   dangling edges (`EDGES_OUT` where `target = id`) survive — the
//!   edge-scrub worker cleans those up.
//! - **HNSW node: tombstoned at forget, dropped at rebuild.** The
//!   grouped FORGET commit tombstones the memory's HNSW node, so the
//!   semantic lane already excludes it. The tombstoned node is dropped
//!   from the graph on the next HNSW maintenance rebuild. Reclamation
//!   does not touch the HNSW.
//! - **HyPE question-vectors purged here as a backstop.** FORGET
//!   removes a memory's durable HyPE rows promptly, but reclamation
//!   re-runs the same idempotent delete so a memory tombstoned before
//!   that path existed (or via a code path that skipped it) can't leave
//!   the redb rows around past grace. The delete is a no-op when the
//!   memory owns no HyPE rows. The tiny `(memory_id -> neighborhood
//!   hash)` gate row is left behind — it's only ever read by the HyPE
//!   refresh worker, which never runs on a gone memory.

use std::cell::OnceCell;
use std::future::Future;
use std::num::NonZeroUsize;
use std::pin::Pin;
use std::rc::Rc;
use std::sync::Arc;
use std::time::Duration;

use brain_core::{MemoryId, NamespaceId, SpaceId};
use brain_metadata::cascade::ForgetGrace;
use brain_metadata::tables::memory::{restore_deadline, MEMORIES_TABLE};
use brain_ops::RealWriterHandle;
use redb::ReadableTable;
use tracing::trace;

use super::placements::PlacementPass;
use crate::clock::WorkerClock;
use crate::config::{WorkerConfig, WorkerKind};
use crate::context::WorkerContext;
use crate::error::WorkerError;
use crate::worker::Worker;

/// Reclaims expired memories through the active generation's records owner.
pub trait SpaceReclaimOwner {
    fn reclaim_expired(
        &self,
        namespace: NamespaceId,
        space: SpaceId,
        now: u64,
        budget: NonZeroUsize,
    ) -> Pin<Box<dyn Future<Output = Result<usize, WorkerError>> + '_>>;
}

pub struct SlotReclamationWorker {
    writer: Arc<RealWriterHandle>,
    owner: Rc<dyn SpaceReclaimOwner>,
    pass: OnceCell<PlacementPass>,
    config: WorkerConfig,
    grace_period: ForgetGrace,
    clock: Rc<dyn WorkerClock>,
}

impl SlotReclamationWorker {
    /// A cycle reads its decision instant and its time limit from `clock`.
    #[must_use]
    pub fn new(
        writer: Arc<RealWriterHandle>,
        owner: Rc<dyn SpaceReclaimOwner>,
        clock: Rc<dyn WorkerClock>,
    ) -> Self {
        Self {
            writer,
            owner,
            clock,
            pass: OnceCell::new(),
            config: WorkerConfig::defaults_for(WorkerKind::SlotReclamation),
            grace_period: ForgetGrace::DEFAULT,
        }
    }

    #[must_use]
    pub fn with_config(mut self, cfg: WorkerConfig) -> Self {
        self.config = cfg;
        self.pass = OnceCell::new();
        self
    }

    #[must_use]
    pub fn with_forget_grace(mut self, grace: ForgetGrace) -> Self {
        self.grace_period = grace;
        self
    }

    fn tombstone_has_expired(grace_nanos: u64, tombstoned_at: u64, now_nanos: u64) -> bool {
        now_nanos >= restore_deadline(tombstoned_at, grace_nanos)
    }

    fn grace_nanos(&self) -> u64 {
        self.grace_period.as_nanos()
    }

    /// Run a cycle with one decision timestamp for scanning, rechecking and WAL.
    pub async fn run_cycle_at(
        &self,
        ctx: &WorkerContext,
        now_nanos: u64,
    ) -> Result<usize, WorkerError> {
        do_reclaim_cycle(self, ctx, now_nanos).await
    }

    #[must_use]
    pub fn grace_period(&self) -> Duration {
        self.grace_period.duration()
    }
}

impl Worker for SlotReclamationWorker {
    fn name(&self) -> &'static str {
        WorkerKind::SlotReclamation.name()
    }
    fn kind(&self) -> WorkerKind {
        WorkerKind::SlotReclamation
    }
    fn config(&self) -> WorkerConfig {
        self.config.clone()
    }
    fn run_cycle<'a>(
        &'a self,
        ctx: &'a WorkerContext,
    ) -> Pin<Box<dyn Future<Output = Result<usize, WorkerError>> + 'a>> {
        Box::pin(async move { self.run_cycle_at(ctx, self.clock.unix_nanos()).await })
    }
}

async fn do_reclaim_cycle(
    worker: &SlotReclamationWorker,
    ctx: &WorkerContext,
    now_nanos: u64,
) -> Result<usize, WorkerError> {
    let mut cfg = worker.config.clone();
    let Some(row_budget) = NonZeroUsize::new(cfg.batch_size) else {
        return Ok(0);
    };
    let grace_nanos = worker.grace_nanos();
    let clock = &worker.clock;
    let started = clock.monotonic_now();
    let elapsed = || clock.monotonic_now().saturating_duration_since(started);
    let mut total_reclaimed = 0usize;
    for metadata in ctx.ops.executor.stores.sweep_targets() {
        // Scan tombstones that have reached their restore deadline.
        let candidates: Vec<MemoryId> = {
            let rtxn = metadata
                .read_txn()
                .map_err(|e| WorkerError::Ops(format!("reclaim read_txn: {e:?}")))?;
            let table = rtxn
                .open_table(MEMORIES_TABLE)
                .map_err(|e| WorkerError::Ops(format!("open MEMORIES: {e:?}")))?;
            let mut out = Vec::with_capacity(cfg.batch_size.min(1024));
            for entry in table
                .iter()
                .map_err(|e| WorkerError::Ops(format!("iter MEMORIES: {e:?}")))?
            {
                let (key, value) = entry.map_err(|e| WorkerError::Ops(format!("row: {e:?}")))?;
                let meta = value.value();
                let Some(ts) = meta.tombstoned_at_unix_nanos else {
                    continue;
                };
                if !SlotReclamationWorker::tombstone_has_expired(grace_nanos, ts, now_nanos) {
                    continue;
                }
                out.push(MemoryId::from_be_bytes(key.value()));
                if out.len() >= cfg.batch_size {
                    break;
                }
            }
            out
        };

        if candidates.is_empty() {
            continue;
        }

        // ── Reclaim phase: one wtxn per memory. ────────────
        let mut reclaimed = 0usize;
        for id in candidates {
            if elapsed() >= cfg.max_runtime {
                break;
            }
            if ctx.is_shutdown() {
                break;
            }
            if worker
                .writer
                .reclaim_memory(id, grace_nanos, now_nanos)
                .await
                .map_err(|e| WorkerError::Ops(format!("slot reclaim: {e}")))?
            {
                reclaimed += 1;
            }
            // Yield between reclamations so we don't monopolise the mutex.
            glommio::executor().yield_if_needed().await;
        }

        trace!(
            reclaimed,
            cycle_ms = elapsed().as_millis() as u64,
            "slot reclamation cycle"
        );
        total_reclaimed = total_reclaimed.saturating_add(reclaimed);
    }
    // The space sweep runs only in the time the tombstone scan left.
    cfg.max_runtime = cfg.max_runtime.saturating_sub(elapsed());
    let space_reclaimed = worker
        .pass
        .get_or_init(|| {
            PlacementPass::new(
                worker.writer.clone(),
                row_budget,
                "slot reclaim",
                worker.clock.clone(),
            )
        })
        .run_cycle(ctx, &cfg, |namespace, space, _, budget| {
            worker
                .owner
                .reclaim_expired(namespace, space, now_nanos, budget)
        })
        .await?;
    Ok(total_reclaimed.saturating_add(space_reclaimed))
}

// Unit fixtures drive the same shared apply without a running WAL task.
#[cfg(test)]
fn reclaim_one(
    metadata: &brain_planner::SharedMetadataDb,
    id: MemoryId,
    grace_nanos: u64,
    now_nanos: u64,
) -> Result<bool, WorkerError> {
    let Some(new_version) = id.version().checked_add(1) else {
        return Ok(false);
    };
    let eligible = {
        let txn = metadata
            .read_txn()
            .map_err(|e| WorkerError::Ops(e.to_string()))?;
        let table = txn
            .open_table(MEMORIES_TABLE)
            .map_err(|e| WorkerError::Ops(e.to_string()))?;
        let row = table
            .get(id.to_be_bytes())
            .map_err(|e| WorkerError::Ops(e.to_string()))?;
        row.is_some_and(|row| {
            row.value()
                .tombstoned_at_unix_nanos
                .is_some_and(|ts| now_nanos >= restore_deadline(ts, grace_nanos))
        })
    };
    if !eligible {
        return Ok(false);
    }
    metadata
        .apply_reclaim(
            0,
            &brain_storage::wal::payload::ReclaimPayload {
                memory_id: id,
                slot_id: id.slot(),
                old_version: id.version(),
                new_version,
                at_unix_nanos: now_nanos,
            },
        )
        .map_err(|e| WorkerError::Ops(e.to_string()))?;
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use brain_metadata::tables::statement::STATEMENTS_BY_EVIDENCE_TABLE;
    use brain_metadata::tables::text::TEXTS_TABLE;

    use brain_core::{MemoryKind, SessionId};
    use brain_metadata::tables::memory::{
        flags, memory_scope_index_put, MemoryMetadata, MEMORIES_BY_SCOPE_TABLE,
    };
    use brain_metadata::MetadataDb;

    use std::cell::{Cell, RefCell};
    use std::sync::atomic::{AtomicBool, Ordering};

    struct UnusedEmbedder;

    impl brain_embed::Dispatcher for UnusedEmbedder {
        fn embed<'a>(&'a self, _: &'a str) -> brain_embed::EmbedFuture<'a> {
            panic!("slot reclamation must not embed")
        }

        fn embed_batch<'a>(&'a self, _: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
            panic!("slot reclamation must not embed")
        }

        fn query_prefix(&self) -> &str {
            ""
        }

        fn fingerprint(&self) -> [u8; 16] {
            [0; 16]
        }
    }

    struct FakeOwner {
        namespace: NamespaceId,
        calls: RefCell<Vec<(SpaceId, u64, usize)>>,
        fail_next: Cell<bool>,
        shutdown_after_visit: Option<Arc<AtomicBool>>,
    }

    impl SpaceReclaimOwner for FakeOwner {
        fn reclaim_expired(
            &self,
            namespace: NamespaceId,
            space: SpaceId,
            now: u64,
            budget: NonZeroUsize,
        ) -> Pin<Box<dyn Future<Output = Result<usize, WorkerError>> + '_>> {
            Box::pin(async move {
                assert_eq!(namespace, self.namespace);
                self.calls.borrow_mut().push((space, now, budget.get()));
                if let Some(shutdown) = &self.shutdown_after_visit {
                    shutdown.store(true, Ordering::Release);
                }
                if self.fail_next.replace(false) {
                    return Err(WorkerError::Ops("owner refused reclaim".into()));
                }
                Ok(1)
            })
        }
    }

    fn placement_fixture() -> (
        tempfile::TempDir,
        Arc<RealWriterHandle>,
        WorkerContext,
        Rc<FakeOwner>,
    ) {
        let root = tempfile::tempdir().unwrap();
        let parts = crate::test_support::shard_parts(root.path());
        let namespace =
            crate::test_support::provision_placements(root.path(), &parts.stores, 1..=3);
        let writer = Arc::new(RealWriterHandle::new(
            parts.stores.clone(),
            parts.hnsw_writer,
        ));
        let executor = crate::test_support::executor_over(
            &parts.stores,
            parts.index,
            Arc::new(UnusedEmbedder),
            writer.clone(),
        );
        let ctx = WorkerContext {
            ops: Rc::new(brain_ops::test_support::ops_context_for_tests_owning_tempdir(executor)),
            shutdown: Arc::new(AtomicBool::new(false)),
        };
        let owner = Rc::new(FakeOwner {
            namespace,
            calls: RefCell::new(Vec::new()),
            fail_next: Cell::new(false),
            shutdown_after_visit: None,
        });
        (root, writer, ctx, owner)
    }

    #[tokio::test]
    async fn placement_reclaim_resumes_after_owner_failure() {
        let (_root, writer, ctx, owner) = placement_fixture();
        owner.fail_next.set(true);
        let mut config = WorkerConfig::defaults_for(WorkerKind::SlotReclamation);
        config.batch_size = 2;
        let worker =
            SlotReclamationWorker::new(writer, owner.clone(), Rc::new(crate::SystemWorkerClock))
                .with_config(config);

        assert!(matches!(
            worker.run_cycle_at(&ctx, 123).await,
            Err(WorkerError::Ops(message)) if message == "owner refused reclaim"
        ));
        assert_eq!(owner.calls.take(), [(SpaceId::from([1; 16]), 123, 2)]);

        assert_eq!(worker.run_cycle_at(&ctx, 456).await.unwrap(), 2);
        assert_eq!(
            owner.calls.take(),
            [
                (SpaceId::from([2; 16]), 456, 2),
                (SpaceId::from([3; 16]), 456, 1)
            ],
        );
    }

    #[tokio::test]
    async fn placement_reclaim_stops_before_next_space_on_shutdown() {
        let (_root, writer, ctx, mut owner) = placement_fixture();
        Rc::get_mut(&mut owner).unwrap().shutdown_after_visit = Some(ctx.shutdown.clone());
        let worker =
            SlotReclamationWorker::new(writer, owner.clone(), Rc::new(crate::SystemWorkerClock));

        assert_eq!(worker.run_cycle_at(&ctx, 123).await.unwrap(), 1);
        assert!(ctx.is_shutdown());
        assert_eq!(owner.calls.borrow().len(), 1);
        assert_eq!(owner.calls.borrow()[0].0, SpaceId::from([1; 16]));
    }

    /// A clock whose every monotonic reading is `step` later than the one before, at one
    /// fixed Unix instant.
    struct SteppingClock {
        start: std::time::Instant,
        step: Duration,
        readings: Cell<u32>,
        unix_nanos: u64,
    }

    impl SteppingClock {
        fn new(step: Duration, unix_nanos: u64) -> Rc<Self> {
            Rc::new(Self {
                start: std::time::Instant::now(),
                step,
                readings: Cell::new(0),
                unix_nanos,
            })
        }
    }

    impl WorkerClock for SteppingClock {
        fn unix_nanos(&self) -> u64 {
            self.unix_nanos
        }

        fn monotonic_now(&self) -> std::time::Instant {
            let reading = self.readings.get();
            self.readings.set(reading + 1);
            self.start + self.step * reading
        }
    }

    /// The space sweep runs only in the time the tombstone scan left of the cycle's limit:
    /// once the scan has used more than half the limit, a sweep step that takes as long again
    /// is already past the rest, so the sweep visits no space.
    #[tokio::test]
    async fn the_space_sweep_runs_only_in_the_time_the_tombstone_scan_left() {
        let mut config = WorkerConfig::defaults_for(WorkerKind::SlotReclamation);
        config.max_runtime = Duration::from_secs(10);

        let (_root, writer, ctx, owner) = placement_fixture();
        let clock = SteppingClock::new(Duration::from_secs(6), 7);
        let worker =
            SlotReclamationWorker::new(writer, owner.clone(), clock).with_config(config.clone());
        assert_eq!(worker.run_cycle_at(&ctx, 123).await.unwrap(), 0);
        assert!(owner.calls.borrow().is_empty());

        let (_root, writer, ctx, owner) = placement_fixture();
        let clock = SteppingClock::new(Duration::from_secs(1), 7);
        let worker = SlotReclamationWorker::new(writer, owner.clone(), clock).with_config(config);
        assert_eq!(worker.run_cycle_at(&ctx, 123).await.unwrap(), 3);
        assert_eq!(owner.calls.borrow().len(), 3);
    }

    /// A scheduled cycle decides at the instant its clock reads, and every space it sweeps
    /// is reclaimed as of that one instant.
    #[tokio::test]
    async fn a_scheduled_cycle_reclaims_as_of_its_clocks_instant() {
        let (_root, writer, ctx, owner) = placement_fixture();
        let clock = SteppingClock::new(Duration::ZERO, 1_700_000_000_000_000_000);
        let worker = SlotReclamationWorker::new(writer, owner.clone(), clock);
        assert_eq!(Worker::run_cycle(&worker, &ctx).await.unwrap(), 3);
        let instants: Vec<_> = owner.calls.borrow().iter().map(|call| call.1).collect();
        assert_eq!(instants, [1_700_000_000_000_000_000; 3]);
    }

    /// A fixture store with key material attached.
    ///
    /// Every per-memory payload is sealed, so a store with no key source
    /// writes none — which is the state to be in, and the wrong state for a
    /// reclamation fixture whose whole subject is payload rows that exist and
    /// then do not.
    fn open_shared() -> (tempfile::TempDir, Arc<MetadataDb>) {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("meta.redb"))
            .unwrap()
            .with_entity_keys(Arc::new(
                brain_metadata::tables::entity_mention::fixture_entity_keys(),
            ));
        (dir, Arc::new(db))
    }

    /// Seed the metadata, text, artifact bundle, and vector frame retained
    /// by a soft forget until grace expires.
    fn seed_soft_forgotten(db: &MetadataDb, id: MemoryId, tombstoned_at: u64) {
        let mut row = MemoryMetadata::new_active(
            id,
            NamespaceId::SYSTEM,
            SpaceId::default(),
            SessionId(1),
            id.slot(),
            id.version(),
            None,
            brain_core::TrustTier::Observed,
            MemoryKind::Episodic,
            [0xAB; 16],
            0.5,
            11,
            1_000,
        );
        row.flags &= !flags::ACTIVE;
        row.tombstoned_at_unix_nanos = Some(tombstoned_at);

        let key = id.to_be_bytes();
        let wtxn = db.write_txn().unwrap();
        {
            let mut m = wtxn.open_table(MEMORIES_TABLE).unwrap();
            m.insert(&key, &row).unwrap();
        }
        brain_metadata::space_stats::record_transition(
            &wtxn,
            &brain_metadata::space_stats::StatsBudget::PER_SPACE,
            None,
            Some(brain_metadata::space_stats::StatsImage::of(&row)),
        )
        .unwrap();
        brain_metadata::tables::memory_payload::put_text_self_scoped(
            &wtxn,
            db.subject_keys(),
            id,
            b"hello world",
        )
        .unwrap();
        memory_scope_index_put(&wtxn, row.namespace_id, row.space_id_bytes, key).unwrap();
        wtxn.commit().unwrap();

        // Publish the artifact bundle and a durable frame pointer.
        let wtxn = db.write_txn().unwrap();
        let dim = brain_embed::VECTOR_DIM;
        let record =
            brain_ops::memory_artifact::sync_record(key, 0, 0.5, 1_000, None, dim as u32, 11);
        brain_ops::memory_artifact::put_sync_artifact(
            &wtxn,
            Some(&brain_metadata::tables::entity_mention::fixture_entity_keys()),
            &brain_metadata::tables::memory_payload::keying_of_row_in_write(&wtxn, id).unwrap(),
            key,
            record,
            Vec::new(),
        )
        .unwrap();
        brain_metadata::memory_frames::append_memory_frame(
            db,
            &wtxn,
            id,
            &[0.1; brain_embed::VECTOR_DIM],
        )
        .unwrap();
        wtxn.commit().unwrap();
    }

    /// Grace expiry removes the row, text, artifacts, and vector pointer.
    /// Sealed frame bytes remain until compaction.
    #[test]
    fn reclaim_purges_text_and_artifact_after_grace() {
        let (_dir, db) = open_shared();
        let id = MemoryId::pack(1, 5, 0);
        let key = id.to_be_bytes();
        let tombstoned_at = 10_000u64;
        seed_soft_forgotten(&db, id, tombstoned_at);

        // Pre-reclaim: everything is present.
        {
            let rtxn = db.read_txn().unwrap();
            assert!(rtxn
                .open_table(MEMORIES_TABLE)
                .unwrap()
                .get(&key)
                .unwrap()
                .is_some());
            assert!(rtxn
                .open_table(TEXTS_TABLE)
                .unwrap()
                .get(&key)
                .unwrap()
                .is_some());
            assert!(brain_metadata::memory_frames::read_memory_frame(
                &db,
                &rtxn,
                brain_core::MemoryId::from_be_bytes(key),
            )
            .expect("the vector opens")
            .is_some());
        }

        // Reclamation begins at the restore deadline.
        let reclaimed = reclaim_one(&db, id, 1, tombstoned_at + 1).unwrap();
        assert!(reclaimed, "an eligible tombstone must be reclaimed");

        // Reclamation removes the row, text, artifacts, and vector pointer.
        let rtxn = db.read_txn().unwrap();
        assert!(
            rtxn.open_table(MEMORIES_TABLE)
                .unwrap()
                .get(&key)
                .unwrap()
                .is_none(),
            "MEMORIES row must be reclaimed"
        );
        assert!(
            rtxn.open_table(TEXTS_TABLE)
                .unwrap()
                .get(&key)
                .unwrap()
                .is_none(),
            "plaintext must be purged after grace"
        );
        assert!(
            brain_metadata::memory_frames::read_memory_frame(
                &db,
                &rtxn,
                brain_core::MemoryId::from_be_bytes(key),
            )
            .expect("the read does not fault")
            .is_none(),
            "artifact vector must be unresolvable after grace"
        );
        assert!(brain_metadata::memory_vector_pointer_get(&rtxn, id)
            .unwrap()
            .is_none());
    }

    /// Regression: reclamation must strip any residual
    /// STATEMENTS_BY_EVIDENCE rows keyed on the reclaimed memory, so a
    /// hard-forgotten memory (immediate reclaim) or a pre-existing
    /// orphan can never leave a dangling reverse-index entry whose
    /// primary memory is gone. Mirrors the RELATION_BY_EVIDENCE cleanup.
    #[test]
    fn reclaim_strips_residual_statement_evidence_rows() {
        use brain_metadata::tables::scope::RowScope;

        let (_dir, db) = open_shared();
        let id = MemoryId::pack(1, 7, 0);
        let tombstoned_at = 10_000u64;
        seed_soft_forgotten(&db, id, tombstoned_at);

        // The seeded memory carries the SYSTEM/default scope. Plant two
        // residual evidence rows keyed on it (as if a cascade had been
        // skipped), plus a row for an UNRELATED memory that must survive.
        let scope = RowScope::new(NamespaceId::SYSTEM, SpaceId::default());
        let other = MemoryId::pack(2, 8, 0);
        let stmt_a = [0x11u8; 16];
        let stmt_b = [0x22u8; 16];
        {
            let wtxn = db.write_txn().unwrap();
            {
                let mut t = wtxn.open_table(STATEMENTS_BY_EVIDENCE_TABLE).unwrap();
                t.insert(
                    &(
                        scope.namespace_id,
                        scope.space_id_bytes,
                        id.to_be_bytes(),
                        stmt_a,
                    ),
                    &(),
                )
                .unwrap();
                t.insert(
                    &(
                        scope.namespace_id,
                        scope.space_id_bytes,
                        id.to_be_bytes(),
                        stmt_b,
                    ),
                    &(),
                )
                .unwrap();
                t.insert(
                    &(
                        scope.namespace_id,
                        scope.space_id_bytes,
                        other.to_be_bytes(),
                        stmt_a,
                    ),
                    &(),
                )
                .unwrap();
            }
            wtxn.commit().unwrap();
        }

        let reclaimed = reclaim_one(&db, id, 1, tombstoned_at + 1).unwrap();
        assert!(reclaimed, "an eligible tombstone must be reclaimed");

        let rtxn = db.read_txn().unwrap();
        let t = rtxn.open_table(STATEMENTS_BY_EVIDENCE_TABLE).unwrap();
        // No residual rows remain for the reclaimed memory.
        let lo = (
            scope.namespace_id,
            scope.space_id_bytes,
            id.to_be_bytes(),
            [0u8; 16],
        );
        let hi = (
            scope.namespace_id,
            scope.space_id_bytes,
            id.to_be_bytes(),
            [0xFFu8; 16],
        );
        assert_eq!(
            t.range(lo..=hi).unwrap().count(),
            0,
            "reclaim must strip residual evidence rows for the reclaimed memory"
        );
        // The unrelated memory's row is untouched.
        assert!(t
            .get(&(
                scope.namespace_id,
                scope.space_id_bytes,
                other.to_be_bytes(),
                stmt_a
            ))
            .unwrap()
            .is_some());
    }

    /// A space holds a forgotten memory for as long as the memory's row
    /// exists, and stops holding it when reclamation removes that row. The
    /// space erase enumerates the space through this index, so an entry left
    /// behind would name a memory the erase can no longer reach, and an entry
    /// dropped at tombstone time would hide a forgotten memory from the erase
    /// altogether.
    #[test]
    fn reclaim_drops_the_space_membership_entry_a_tombstone_keeps() {
        let (_dir, db) = open_shared();
        let id = MemoryId::pack(1, 11, 0);
        let tombstoned_at = 10_000u64;
        seed_soft_forgotten(&db, id, tombstoned_at);

        // A second memory in the same space, never forgotten: the reclaim
        // must leave its membership entry alone.
        let sibling = MemoryId::pack(1, 12, 0);
        let namespace_id = NamespaceId::SYSTEM.raw();
        let space_id_bytes: [u8; 16] = SpaceId::default().into();
        {
            let wtxn = db.write_txn().unwrap();
            memory_scope_index_put(&wtxn, namespace_id, space_id_bytes, sibling.to_be_bytes())
                .unwrap();
            wtxn.commit().unwrap();
        }

        let names = |memory: MemoryId| {
            let rtxn = db.read_txn().unwrap();
            rtxn.open_table(MEMORIES_BY_SCOPE_TABLE)
                .unwrap()
                .get(&(namespace_id, space_id_bytes, memory.to_be_bytes()))
                .unwrap()
                .is_some()
        };

        // The tombstone alone does not end membership: reclamation declines
        // before grace, and the entry is still there.
        assert!(
            !reclaim_one(&db, id, 1, tombstoned_at).unwrap(),
            "must not reclaim before grace expiry"
        );
        assert!(
            names(id),
            "a tombstoned memory is still a memory the space holds"
        );

        // At the deadline the row and its membership entry are removed.
        assert!(reclaim_one(&db, id, 1, tombstoned_at + 1).unwrap());
        assert!(
            !names(id),
            "no membership entry may outlive the memory row it addresses"
        );
        assert!(
            names(sibling),
            "reclaiming one memory must not unname the space's others"
        );
    }

    #[test]
    fn memories_forget_grace_reaches_workers() {
        let configured_grace = ForgetGrace::new(Duration::from_secs(2)).unwrap();
        let (_root, writer, _ctx, owner) = placement_fixture();
        let reclaim = SlotReclamationWorker::new(writer, owner, Rc::new(crate::SystemWorkerClock))
            .with_forget_grace(configured_grace);
        let collect = crate::EntityCollectWorker::new().with_forget_grace(configured_grace);
        assert_eq!(collect.grace_period(), configured_grace.duration());

        let tombstoned_at = 10_000_000_000;
        let deadline = 12_000_000_000;
        assert!(!SlotReclamationWorker::tombstone_has_expired(
            reclaim.grace_nanos(),
            tombstoned_at,
            deadline - 1,
        ));
        assert!(SlotReclamationWorker::tombstone_has_expired(
            reclaim.grace_nanos(),
            tombstoned_at,
            deadline,
        ));
    }

    /// Reclamation starts when grace expires.
    #[test]
    fn reclaim_skips_before_grace() {
        let (_dir, db) = open_shared();
        let id = MemoryId::pack(1, 6, 0);
        let tombstoned_at = 10_000u64;
        seed_soft_forgotten(&db, id, tombstoned_at);

        // One nanosecond remains in the restore window.
        let reclaimed = reclaim_one(&db, id, 1, tombstoned_at).unwrap();
        assert!(!reclaimed, "must not reclaim before grace expiry");

        let rtxn = db.read_txn().unwrap();
        assert!(rtxn
            .open_table(TEXTS_TABLE)
            .unwrap()
            .get(&id.to_be_bytes())
            .unwrap()
            .is_some());
    }

    /// Grace-expiry reclamation must also reap the memory's soft-FORGET
    /// undo-log rows, so a post-grace forget is irreversible and the undo
    /// journal never leaks.
    #[test]
    fn reclaim_reaps_forget_undo_rows_after_grace() {
        use brain_metadata::tables::forget_undo::{
            forget_undo_key, outcome, record_kind, ForgetUndoRecord, FORGET_UNDO_LOG_TABLE,
        };
        let (_dir, db) = open_shared();
        let id = MemoryId::pack(1, 7, 0);
        let mem = id.to_be_bytes();
        let scope = brain_metadata::RowScope::new(NamespaceId::SYSTEM, SpaceId::default());
        let tombstoned_at = 10_000u64;
        seed_soft_forgotten(&db, id, tombstoned_at);

        // Seed two undo rows keyed on this memory (a statement + a relation).
        let dep_a = [0x11u8; 16];
        let dep_b = [0x22u8; 16];
        {
            let wtxn = db.write_txn().unwrap();
            {
                let mut t = wtxn.open_table(FORGET_UNDO_LOG_TABLE).unwrap();
                let rec = ForgetUndoRecord {
                    record_kind: record_kind::STATEMENT,
                    dropped_memory_id_bytes: mem,
                    dropped_source_group_id: 1,
                    dropped_confidence_milli: 900,
                    dropped_timestamp_unix_nanos: 1_000,
                    dropped_extractor_id: 0,
                    prior_confidence: 0.9,
                    prior_is_current: 1,
                    prior_tombstone_reason: 0,
                    prior_overflow_id_bytes: None,
                    outcome: outcome::TOMBSTONED,
                    grace_expiry_unix_nanos: tombstoned_at + 100,
                };
                t.insert(&forget_undo_key(scope, mem, dep_a), &rec).unwrap();
                let mut rel = rec.clone();
                rel.record_kind = record_kind::RELATION;
                t.insert(&forget_undo_key(scope, mem, dep_b), &rel).unwrap();
            }
            wtxn.commit().unwrap();
        }

        // Grace expired → reclaim.
        let reclaimed = reclaim_one(&db, id, 1, tombstoned_at + 1).unwrap();
        assert!(reclaimed);

        // Undo rows for this memory are gone.
        let rtxn = db.read_txn().unwrap();
        let t = rtxn.open_table(FORGET_UNDO_LOG_TABLE).unwrap();
        assert!(t
            .get(&forget_undo_key(scope, mem, dep_a))
            .unwrap()
            .is_none());
        assert!(t
            .get(&forget_undo_key(scope, mem, dep_b))
            .unwrap()
            .is_none());
    }

    /// Reclamation must retire the slot it frees: the version row outlives the
    /// memory row, and its next occupant is minted one version higher.
    #[test]
    fn reclaim_retires_the_vacated_slot() {
        use brain_metadata::tables::slot_version::SLOT_VERSIONS_TABLE;

        let (_dir, db) = open_shared();
        let id = MemoryId::pack(1, 9, 1);
        let tombstoned_at = 10_000u64;
        seed_soft_forgotten(&db, id, tombstoned_at);

        assert!(reclaim_one(&db, id, 1, tombstoned_at + 1).unwrap());

        let rtxn = db.read_txn().unwrap();
        let versions = rtxn.open_table(SLOT_VERSIONS_TABLE).unwrap();
        assert_eq!(
            versions.get(&id.slot()).unwrap().unwrap().value(),
            id.version() + 1,
            "the freed slot must carry the version its next occupant is minted with"
        );
    }

    /// Reclaiming a memory leaves its slot below the persistent arena cursor,
    /// so a later allocation receives a distinct slot.
    #[test]
    fn reclaimed_memory_id_is_not_reminted_after_restart() {
        use brain_metadata::tables::id_cursor::{reserve_arena_slot_run, ARENA_SLOT_CURSOR_TABLE};
        use brain_metadata::tables::slot_version::version_for_next_occupant;

        let (_dir, db) = open_shared();
        // The highest-slot memory on the shard, soft-forgotten and past grace.
        let reclaimed = MemoryId::pack(1, 9, 1);
        let tombstoned_at = 10_000u64;
        seed_soft_forgotten(&db, reclaimed, tombstoned_at);
        {
            let wtxn = db.write_txn().unwrap();
            wtxn.open_table(ARENA_SLOT_CURSOR_TABLE)
                .unwrap()
                .insert(&(), &reclaimed.slot())
                .unwrap();
            wtxn.commit().unwrap();
        }
        assert!(reclaim_one(&db, reclaimed, 1, tombstoned_at + 1).unwrap());

        let next_slot = {
            let wtxn = db.write_txn().unwrap();
            let (first, _) = reserve_arena_slot_run(&wtxn, 1).unwrap();
            wtxn.commit().unwrap();
            first
        };
        assert!(
            next_slot > reclaimed.slot(),
            "the freed slot must stay below the arena slot cursor"
        );
        let rtxn = db.read_txn().unwrap();
        // The minter's own read, not a stand-in for it: a test that packs its
        // own version cannot tell whether the writer reads the same rows.
        let mint = |slot: u64| {
            let version = version_for_next_occupant(&rtxn, reclaimed.namespace(), slot).unwrap();
            MemoryId::pack(reclaimed.namespace().raw(), slot, version)
        };
        assert_ne!(
            mint(next_slot),
            reclaimed,
            "the slot the counter seeds to must not reproduce the reclaimed id"
        );
        assert_ne!(
            mint(reclaimed.slot()),
            reclaimed,
            "even minting on the freed slot must not reproduce the reclaimed id"
        );
    }

    /// The removal and the retirement share one store, and it is the store the
    /// id minter reads. Asserted through the minter's own read rather than
    /// inferred from a version number: a retirement filed anywhere else is a
    /// guard that never engages, and the mint it was meant to raise comes back
    /// at version 1.
    #[test]
    fn the_retirement_and_the_removed_row_share_the_store_the_minter_reads() {
        use brain_metadata::tables::slot_version::version_for_next_occupant;

        let (_dir, db) = open_shared();
        let reclaimed = MemoryId::pack(1, 9, 1);
        let tombstoned_at = 10_000u64;
        seed_soft_forgotten(&db, reclaimed, tombstoned_at);
        assert!(reclaim_one(&db, reclaimed, 1, tombstoned_at + 1).unwrap());

        let rtxn = db.read_txn().unwrap();
        assert!(
            rtxn.open_table(MEMORIES_TABLE)
                .unwrap()
                .get(&reclaimed.to_be_bytes())
                .unwrap()
                .is_none(),
            "the row left this store",
        );
        assert_eq!(
            version_for_next_occupant(&rtxn, reclaimed.namespace(), reclaimed.slot()).unwrap(),
            reclaimed.version() + 1,
            "and the retirement the minter reads is in the same store",
        );
    }
}
