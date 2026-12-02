//! Real per-shard write surface.
//!
//! Implements `brain_planner::WriterHandle` against real
//! `MetadataDb` + `HnswWriter`. Idempotency lives here: the
//! lookup-then-act protocol writes the response payload in the
//! **same redb txn** as the memory row, so a replay can never observe
//! a committed row without its cached response.
//!
//! Every write appends to the per-shard WAL through the writer's
//! [`WalSink`] before it mutates redb. A writer built without a sink
//! (unit tests, no shard) commits to redb with no WAL append and lets
//! the EventBus mint the LSN.
//!
//! Concurrency: every interior mutable piece is `Mutex`-wrapped.
//! Concurrent submits serialise on the metadata mutex; throughput is
//! bounded by redb's single-writer-per-database lock, which matches
//! the single-writer-per-shard discipline.
//!
//! ## Edge maintenance
//!
//! - **Encode-inline edges**: each `EncodeOpEdge`
//!   targeting a live memory is inserted into `edges_out` + `edges_in`
//!   via [`brain_metadata::tables::edge::link`], and the source /
//!   target memory rows' `edges_out_count` / `edges_in_count` denorms
//!   are bumped — all inside the same write txn as the memory row.
//! - **LINK**: same pattern. `do_link` returns
//!   `already_existed=true` when the canonical `(source, kind, target)`
//!   was present (overwrite-weight semantics, no count bump).
//! - **UNLINK**: non-existent edge is a no-op
//!   (`removed=false`), not an error. Successful unlink decrements
//!   both counts.

use std::collections::{HashMap, HashSet, VecDeque};
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use brain_core::{EntityId, MemoryId, NamespaceId, SpaceId};
use brain_index::entity_hnsw::EntityHnswIndex;
use brain_index::hype_hnsw::HypeHnswIndex;
use brain_index::statement_question_hnsw::StatementQuestionHnswIndex;
use brain_index::Writer as HnswWriter;
use brain_planner::{SharedMetadataDb, WriterError, WriterHandle};
use brain_storage::frames::pipeline::FrameAppender;
use parking_lot::{Mutex, RwLock};
use uuid::Uuid;

use crate::subscribe::EventBus;

/// The gate state one space's writes and reclamation passes share.
type SpaceGate = Arc<Mutex<FrameGateState>>;

/// Per-space exclusion between concurrent frame writes and exclusive reclamation.
#[derive(Default)]
struct FrameLifecycleGate {
    spaces: Mutex<HashMap<(NamespaceId, SpaceId), SpaceGate>>,
}

#[derive(Default)]
struct FrameGateState {
    writes: usize,
    waiting_passes: usize,
    passing: bool,
    waiters: Vec<std::task::Waker>,
}

impl FrameGateState {
    fn wait(&mut self, waker: &std::task::Waker) {
        if !self.waiters.iter().any(|old| old.will_wake(waker)) {
            self.waiters.push(waker.clone());
        }
    }
}

fn wake_frame_waiters(waiters: Vec<std::task::Waker>) {
    for waiter in waiters {
        waiter.wake();
    }
}

impl FrameLifecycleGate {
    fn space(&self, namespace: NamespaceId, space: SpaceId) -> Arc<Mutex<FrameGateState>> {
        self.spaces
            .lock()
            .entry((namespace, space))
            .or_default()
            .clone()
    }

    async fn write(&self, namespace: NamespaceId, space: SpaceId) -> Arc<FrameWriteGuard> {
        let state = self.space(namespace, space);
        std::future::poll_fn(|cx| {
            let mut state = state.lock();
            if !state.passing && state.waiting_passes == 0 {
                state.writes += 1;
                std::task::Poll::Ready(())
            } else {
                state.wait(cx.waker());
                std::task::Poll::Pending
            }
        })
        .await;
        Arc::new(FrameWriteGuard(state))
    }

    async fn pass(&self, namespace: NamespaceId, space: SpaceId) -> FramePassGuard {
        let state = self.space(namespace, space);
        state.lock().waiting_passes += 1;
        let mut guard = FramePassGuard {
            state,
            acquired: false,
        };
        std::future::poll_fn(|cx| {
            let mut state = guard.state.lock();
            if state.writes == 0 && !state.passing {
                state.waiting_passes -= 1;
                state.passing = true;
                std::task::Poll::Ready(())
            } else {
                state.wait(cx.waker());
                std::task::Poll::Pending
            }
        })
        .await;
        guard.acquired = true;
        guard
    }
}

/// The last owner releases the write, including an outstanding blocking append.
struct FrameWriteGuard(Arc<Mutex<FrameGateState>>);

impl Drop for FrameWriteGuard {
    fn drop(&mut self) {
        let waiters = {
            let mut state = self.0.lock();
            state.writes -= 1;
            std::mem::take(&mut state.waiters)
        };
        wake_frame_waiters(waiters);
    }
}

/// Exclusive ownership of a space's frame lifecycle until dropped.
/// Readers and subject-key destruction are outside this gate.
pub struct FramePassGuard {
    state: Arc<Mutex<FrameGateState>>,
    acquired: bool,
}

impl Drop for FramePassGuard {
    fn drop(&mut self) {
        let waiters = {
            let mut state = self.state.lock();
            if self.acquired {
                state.passing = false;
            } else {
                state.waiting_passes -= 1;
            }
            std::mem::take(&mut state.waiters)
        };
        wake_frame_waiters(waiters);
    }
}

/// Real per-shard writer backed by `MetadataDb` + `HnswWriter`. A
/// production writer additionally carries the WAL sink, the event bus
/// and the derivation-worker channels; each of those is optional so a
/// unit-test writer can run without a shard around it.
pub struct RealWriterHandle {
    /// Namespace→store resolver. A write is applied to the store its own
    /// [`Write::namespace`] names, so a batch can never land in another
    /// tenant's database.
    stores: brain_planner::executor::context::NamespaceStores,
    /// One exclusive memory-frame appender per namespace and space, opened through
    /// `stores.namespace_paths(namespace)?.space(space)`. Successful writes retain
    /// their appender until a reclamation pass closes it or this writer is dropped.
    /// Failed frame stages evict their appender so staged rows cannot enter another
    /// write. Appender mutation and I/O run only on blocking workers.
    frame_appenders: Arc<Mutex<HashMap<(NamespaceId, SpaceId), FrameAppender>>>,
    frame_io: submit::FrameIo,
    frame_lifecycle: FrameLifecycleGate,
    #[cfg(test)]
    frame_commit_pause: Mutex<
        Option<(
            tokio::sync::oneshot::Sender<()>,
            tokio::sync::oneshot::Receiver<()>,
        )>,
    >,
    hnsw_writer: Mutex<HnswWriter>,
    erasure_indexes: Option<ErasureIndexes>,
    /// Per-memory lifecycle exclusion. The short mutex protects the set only;
    /// an owned reservation spans WAL awaits without holding a mutex guard.
    memory_lifecycle: Mutex<HashSet<MemoryId>>,
    /// The run of arena slots this writer may still hand out, as a half-open
    /// `[next, end)` of slot indices reserved from the store's persisted cursor.
    /// A slot is never handed out before the cursor has already moved past it, so
    /// a crash loses the rest of the run instead of re-issuing a live slot.
    slots: Mutex<SlotRun>,
    /// The embedding model this shard's vectors were produced by,
    /// read from the arena header at boot by
    /// [`RealWriterHandle::seed_embedding_model`]. Every vector-bearing
    /// write must carry this fingerprint; one that does not is refused
    /// before the WAL append. `None` on a writer with no arena behind
    /// it — the unit-test writers — which enforce nothing.
    embedding_model_fp_active: Option<[u8; 16]>,
    /// The space this writer reports through
    /// [`WriterHandle::space_id`], which the typed-graph event
    /// emitter stamps on every envelope it publishes. Memory and
    /// typed-graph rows take their scope from the submitted `Write`,
    /// not from here. No production caller sets it, so on a running
    /// shard it stays nil and only tests pin it.
    space_id: SpaceId,
    /// Change-feed publisher. Single-op encode/forget
    /// commits and TXN_COMMIT batches publish here *after* the redb
    /// commit() succeeds. Optional so existing callers don't break
    /// (defaults to no publication — events are dropped on the floor).
    events: Option<Arc<EventBus>>,
    /// WAL append sink. When `Some`, every write
    /// op appends a typed [`brain_storage::wal::payload::WalPayload`]
    /// record to the WAL **before** mutating redb — establishing the
    /// durability barrier. The returned LSN is stamped
    /// onto the published event so subscribe-replay finds the right
    /// position. When `None`, the write commits to redb with no WAL
    /// append and the EventBus mints the LSN — the shape unit tests
    /// that don't spin up a shard run in.
    wal_sink: Option<Arc<dyn wal_sink::WalSink>>,
    /// Optional non-blocking sender feeding the per-shard
    /// AutoEdgeWorker. Each successful ENCODE enqueues
    /// `(memory_id, vector)` post-fsync + post-commit + post-HNSW; the
    /// worker drains the channel and writes SimilarTo edges back into
    /// the unified edge tables. `None` means the worker isn't wired
    /// for this build (gated by config); enqueue becomes a no-op.
    // A real shard wires this at spawn; the field stays `Option` only
    // for unit-test writers that run without a shard or with the
    // AutoEdgeWorker not provisioned.
    auto_edge_tx: Option<flume::Sender<AutoEdgeEnqueue>>,
    /// Optional non-blocking sender feeding the per-shard
    /// ExtractorWorker. Each successful ENCODE enqueues
    /// `(memory_id, text)` post-WAL-fsync + post-commit + post-HNSW;
    /// the worker drains the channel and runs the three-tier
    /// extractor pipeline against the text. `None` means the writer
    /// runs without a shard (unit tests); enqueue becomes a no-op. The
    /// `Arc<str>` keeps the payload cheap to push and avoids the
    /// worker re-reading text from the metadata DB on a hot path.
    // Extraction is always-on, so a real shard always wires this at
    // spawn; the field stays `Option` only for unit-test writers that
    // run without a shard.
    extractor_tx: Option<flume::Sender<ExtractorEnqueue>>,
    /// Optional non-blocking sender feeding the per-shard
    /// TemporalEdgeWorker. Each successful ENCODE enqueues
    /// `(memory_id, space_id, session_id, created_at_unix_nanos)`
    /// post-commit; the worker looks up the previous memory for the
    /// same space + context in `MEMORIES_BY_SPACE_TIMELINE_TABLE`
    /// and writes a `FollowedBy` auto-edge with decay-weighted
    /// strength. `None` → worker disabled.
    temporal_edge_tx: Option<flume::Sender<TemporalEdgeEnqueue>>,
    /// Shared metric handle for the AutoEdgeWorker family. When
    /// wired (production), `try_enqueue_auto_edge` bumps `drops_total`
    /// on `Full`. The worker holds the same `Arc` and publishes
    /// edges-written / cycle-duration / neighbours-found into it.
    /// `None` in test fixtures that don't care about observability.
    auto_edge_metrics: Option<Arc<crate::metrics::AutoEdgeMetrics>>,
    /// Companion to [`Self::auto_edge_metrics`] for the extractor
    /// pipeline. Writer bumps `drops_total`; worker publishes the
    /// rest.
    extractor_metrics: Option<Arc<crate::metrics::ExtractorMetrics>>,
    /// Companion to [`Self::auto_edge_metrics`] for the
    /// TemporalEdgeWorker. Writer bumps `drops_total` on `Full`;
    /// the worker publishes edges-written / cycle-duration / skip
    /// reasons.
    temporal_edge_metrics: Option<Arc<crate::metrics::TemporalEdgeMetrics>>,
    /// Optional non-blocking sender feeding the per-shard
    /// ForgetCascadeWorker. Each successful `Phase::Tombstone(Memory)`
    /// (soft or hard) enqueues a [`ForgetCascadeJob`] post-commit; the
    /// worker drains the channel and runs the
    /// `cascade_forget_to_statements` + `cascade_forget_to_edges`
    /// pipeline so statements citing the forgotten memory get
    /// re-derived (or supersede-with-null when evidence empties)
    /// before any reader sees them at stale confidence. `None` when
    /// the worker isn't wired (test fixtures, builds where the
    /// cascade is disabled). The enqueue is best-effort: a full
    /// channel logs a warn and drops; the FORGET op itself never
    /// fails due to cascade backpressure.
    forget_cascade_tx: Option<flume::Sender<ForgetCascadeJob>>,
    /// Companion to [`Self::auto_edge_metrics`] for the
    /// ForgetCascadeWorker. Writer bumps `drops_total` on `Full`;
    /// the worker publishes per-cascade counts.
    forget_cascade_metrics: Option<Arc<crate::metrics::ForgetCascadeMetrics>>,
    /// Optional non-blocking sender feeding the per-shard
    /// SchemaMigrationWorker. Each successful `Phase::UpsertSchema`
    /// enqueues a [`SchemaFlagSweepJob`] post-commit; the worker drains
    /// the channel and re-aligns the `OUTSIDE_ACTIVE_SCHEMA` flag bit
    /// across the namespace's statements against the just-committed
    /// schema vocabulary. Without this signal the in-line sweep would
    /// run inside the upload's redb wtxn and pay full-table scan cost
    /// before ack — moving it post-commit keeps SCHEMA_UPLOAD latency
    /// bounded. `None` when the worker isn't wired (test fixtures /
    /// no-typed-graph deployments). Best-effort: a full channel logs a
    /// warn and drops; the upload itself never fails on backpressure.
    schema_flag_sweep_tx: Option<flume::Sender<SchemaFlagSweepJob>>,
    /// Companion to [`Self::auto_edge_metrics`] for the
    /// SchemaMigrationWorker. Writer bumps `drops_total` on `Full`;
    /// the worker publishes per-sweep counts.
    schema_flag_sweep_metrics: Option<Arc<crate::metrics::SchemaMigrationMetrics>>,
    /// Optional memory tantivy dispatcher. Wired by the shard's
    /// spawn path when the deployment has a tantivy handle. After
    /// each successful ENCODE (single op or TXN batch) the writer
    /// dispatches a `MemoryTextOp::Upsert` so lexical search sees
    /// the new memory in the same coordinate system as HNSW + redb.
    /// Lives on the writer (not the outer handler) so the batch
    /// path doesn't have to know about lexical indexing.
    memory_text_dispatcher: Option<Arc<crate::index::text_indexer::MemoryTextDispatcher>>,
    /// Per-shard question-bridge pool, shared with the retriever, the
    /// StatementEmbedWorker and the rebuild path. A committed
    /// `Phase::Tombstone(Statement)` tombstones every question point the
    /// statement owns, so the pool stops spending probe slots on a
    /// retired statement before the next rebuild. `None` on a writer
    /// with no shard behind it, where the phase has no index effect.
    statement_question_index: Option<Arc<RwLock<StatementQuestionHnswIndex>>>,
    /// Per-writer idempotency cache for the universal `submit(Write)`
    /// path. Distinct from the redb-backed substrate cache (which keys
    /// by `RequestId` and lives in `IDEMPOTENCY_TABLE`). The two will
    /// merge once this cache becomes redb-backed and keys by
    /// `WriteId`.
    write_idempotency: Arc<submit::WriteIdempotencyCache>,
    /// Writer-level metric family. Bumped per submitted phase, per
    /// idempotency-cache outcome, per WAL-skip, per apply error. Always
    /// present — defaults to a fresh `Arc<WriterMetrics>` on construction;
    /// the server's exposition layer reads the shared snapshot.
    writer_metrics: Arc<crate::metrics::WriterMetrics>,
    /// Per-shard contiguous redb-committed LSN watermark. The WAL drain
    /// reserves each writer range when its LSNs are assigned, and
    /// [`Self::submit`] commits or abandons that range after the redb
    /// transaction resolves. The checkpoint path reads the published
    /// frontier (via the shared handle) as `CHECKPOINT_END.durable_lsn`,
    /// so a snapshot can promise only a contiguous prefix whose state is
    /// durable in redb. Defaults to a fresh (zero) handle; the shard shares
    /// its own handle in via
    /// [`Self::with_redb_committed_watermark`].
    redb_committed_watermark: RedbCommittedWatermark,
}

/// Per-shard highest contiguous prefix of WAL LSNs whose writer ranges have
/// resolved successfully in redb, with unresolved ranges tracked between
/// assignment and their commit or abandonment. Checkpoint and subscribe
/// event records are never reserved because they do not mutate redb; a
/// failed write abandons its reserved range so a later real commit can close
/// the prefix across it, matching recovery's treatment of the failed write.
/// Every WAL record at or below [`Self::load`] either reached a successful
/// redb commit, was never reserved because it is a checkpoint or subscribe
/// event record, or belongs to a failed write abandoned beneath a later real
/// commit.
///
/// The frontier is atomic because snapshot code reads it between awaits while
/// the writer and WAL drain update the range state. The mutex protects the
/// reservation queue and the atomic publishes the resulting frontier without
/// making snapshot reads wait for in-flight writes.
#[derive(Clone, Debug)]
pub struct RedbCommittedWatermark(Arc<WatermarkInner>);

#[derive(Debug)]
struct WatermarkInner {
    /// Published highest contiguous committed prefix.
    frontier: AtomicU64,
    pending: Mutex<PendingLsns>,
}

#[derive(Debug)]
struct PendingLsns {
    /// Reserved-but-unresolved inclusive LSN ranges, in ascending LSN
    /// order (reservations always arrive in assignment order).
    outstanding: VecDeque<(u64, u64)>,
    /// Highest `last` over ranges that reached a successful redb commit.
    highest_committed: u64,
}

impl Default for RedbCommittedWatermark {
    fn default() -> Self {
        Self::new()
    }
}

impl RedbCommittedWatermark {
    /// Seed a watermark whose contiguous committed prefix ends at `lsn`.
    #[must_use]
    pub fn sealed_through(lsn: u64) -> Self {
        Self(Arc::new(WatermarkInner {
            frontier: AtomicU64::new(lsn),
            pending: Mutex::new(PendingLsns {
                outstanding: VecDeque::new(),
                highest_committed: lsn,
            }),
        }))
    }

    /// Fresh watermark at LSN 0 (nothing committed yet).
    #[must_use]
    pub fn new() -> Self {
        Self::sealed_through(0)
    }

    /// Reserve an inclusive writer LSN range assigned by the WAL drain.
    ///
    /// The queue stays in ascending LSN order because the WAL drain is
    /// sequential, and `publish_frontier` relies on that ordering to read the
    /// minimum outstanding LSN from the front.
    pub fn reserve(&self, first: u64, last: u64) {
        debug_assert!(first <= last);
        let mut pending = self.0.pending.lock();
        if let Some(&(_, previous_last)) = pending.outstanding.back() {
            debug_assert!(
                previous_last < first,
                "reservations must arrive in LSN-assignment order"
            );
        } else {
            debug_assert!(first > self.0.frontier.load(Ordering::Acquire));
        }
        pending.outstanding.push_back((first, last));
    }

    /// Resolve an inclusive writer LSN range after a successful redb commit.
    pub fn commit(&self, first: u64, last: u64) {
        let mut pending = self.0.pending.lock();
        if let Some(index) = pending
            .outstanding
            .iter()
            .position(|&range| range == (first, last))
        {
            pending.outstanding.remove(index);
        }
        pending.highest_committed = pending.highest_committed.max(last);
        Self::publish_frontier(&self.0, &pending);
    }

    /// Resolve an inclusive writer LSN range whose redb transaction failed.
    pub fn abandon(&self, first: u64, last: u64) {
        let mut pending = self.0.pending.lock();
        if let Some(index) = pending
            .outstanding
            .iter()
            .position(|&range| range == (first, last))
        {
            pending.outstanding.remove(index);
        }
        Self::publish_frontier(&self.0, &pending);
    }

    fn publish_frontier(inner: &WatermarkInner, pending: &PendingLsns) {
        let frontier = match pending.outstanding.front() {
            None => pending.highest_committed,
            Some(&(first, _)) => pending.highest_committed.min(first.saturating_sub(1)),
        };
        inner.frontier.store(frontier, Ordering::Release);
    }

    /// Current highest contiguous committed prefix.
    #[must_use]
    pub fn load(&self) -> u64 {
        self.0.frontier.load(Ordering::Acquire)
    }
}

#[cfg(test)]
mod tests {
    use super::RedbCommittedWatermark;
    use proptest::collection::vec as pvec;
    use proptest::prelude::*;

    #[test]
    fn out_of_order_commit_does_not_cross_an_outstanding_range() {
        let watermark = RedbCommittedWatermark::new();
        watermark.reserve(5, 6);
        watermark.reserve(7, 7);

        watermark.commit(7, 7);
        assert_eq!(watermark.load(), 4);

        watermark.commit(5, 6);
        assert_eq!(watermark.load(), 7);
    }

    #[test]
    fn abandoned_range_does_not_stall_a_later_commit() {
        let watermark = RedbCommittedWatermark::new();
        watermark.reserve(5, 6);
        watermark.reserve(7, 7);

        watermark.abandon(5, 6);
        assert_eq!(watermark.load(), 0);

        watermark.commit(7, 7);
        assert_eq!(watermark.load(), 7);
    }

    #[test]
    fn never_reserved_lsns_are_transparent() {
        let watermark = RedbCommittedWatermark::new();
        watermark.reserve(5, 5);
        watermark.commit(5, 5);
        assert_eq!(watermark.load(), 5);

        watermark.reserve(8, 8);
        watermark.commit(8, 8);
        assert_eq!(watermark.load(), 8);
    }

    /// A restart resumes from the frontier recovery sealed, and that seed
    /// must hold until the writes layered on top of it commit. Recovery
    /// skips every WAL record at or below the published frontier, so a
    /// seed dragged forward by a later out-of-order commit would drop the
    /// writes still in flight beneath it.
    #[test]
    fn recovery_seed_is_the_frontier() {
        let watermark = RedbCommittedWatermark::sealed_through(100);
        assert_eq!(watermark.load(), 100);

        watermark.reserve(101, 102);
        watermark.reserve(103, 103);

        watermark.commit(103, 103);
        assert_eq!(watermark.load(), 100);

        watermark.commit(101, 102);
        assert_eq!(watermark.load(), 103);
    }

    #[test]
    fn frontier_never_regresses_across_scrambled_resolutions() {
        let watermark = RedbCommittedWatermark::new();
        watermark.reserve(5, 5);
        watermark.reserve(6, 7);
        watermark.reserve(8, 10);
        watermark.reserve(11, 11);

        let mut previous = watermark.load();
        for (first, last) in [(8, 10), (11, 11), (6, 7), (5, 5)] {
            watermark.commit(first, last);
            let current = watermark.load();
            assert!(current >= previous);
            previous = current;
        }
        assert_eq!(watermark.load(), 11);
    }

    proptest! {
        #![proptest_config(ProptestConfig {
            cases: 256,
            ..ProptestConfig::default()
        })]

        /// The frontier is a durability claim: every record at or below it
        /// has committed. Recovery trusts that claim and skips those
        /// records, so a frontier reaching over a write still in flight —
        /// or over one that never committed at all — loses acknowledged
        /// data on restart.
        ///
        /// Production supplies every shape this walks: redb transactions
        /// resolve in arbitrary order, reservations are sparse because
        /// checkpoint records and subscribe-replay events consume LSNs
        /// that never reserve, and a failed write abandons its range
        /// instead of committing it. The claim is checked after every
        /// resolution, not only at the end, because the violation is
        /// transient — the frontier can be wrong mid-sequence and right
        /// again once the queue drains.
        #[test]
        fn frontier_never_claims_an_uncommitted_record(
            seed in 0u64..64,
            spec in pvec((0u64..4, 0u64..3, 0u64..64, any::<bool>()), 1..12),
        ) {
            let watermark = RedbCommittedWatermark::sealed_through(seed);

            // Ascending, gapped reservations. `gap` stands for the LSNs
            // consumed by records that never reserve at all.
            let mut ranges: Vec<(u64, u64)> = Vec::with_capacity(spec.len());
            let mut next = seed + 1;
            for &(span, gap, _, _) in &spec {
                let first = next + gap;
                let last = first + span;
                watermark.reserve(first, last);
                ranges.push((first, last));
                next = last + 1;
            }

            // Resolution order: scrambled by the generated sort keys.
            let mut order: Vec<usize> = (0..ranges.len()).collect();
            order.sort_by_key(|&i| (spec[i].2, i));

            let mut outstanding = ranges.clone();
            let mut highest_committed = seed;
            let mut previous = watermark.load();

            for &i in &order {
                let (first, last) = ranges[i];
                if spec[i].3 {
                    watermark.commit(first, last);
                    highest_committed = highest_committed.max(last);
                } else {
                    watermark.abandon(first, last);
                }
                outstanding.retain(|&range| range != (first, last));

                let frontier = watermark.load();
                prop_assert!(
                    frontier >= previous,
                    "frontier regressed from {previous} to {frontier}: a published \
                     durability claim can never be withdrawn"
                );
                previous = frontier;
                prop_assert!(
                    frontier <= highest_committed,
                    "frontier {frontier} claims durability past the highest commit \
                     {highest_committed}"
                );
                for &(out_first, out_last) in &outstanding {
                    prop_assert!(
                        frontier < out_first,
                        "frontier {frontier} covers outstanding range \
                         {out_first}..={out_last}, which recovery would then skip"
                    );
                }
            }

            // The other half: nothing may pin the frontier once every
            // range has resolved — neither the never-reserved gaps nor
            // the abandoned ranges.
            prop_assert_eq!(watermark.load(), highest_committed);
        }
    }
}

/// What the writer pushes into the AutoEdgeWorker's channel after a
/// successful ENCODE. The vector is carried inline so the worker can
/// run `HNSW.search_active` without re-reading from arena or HNSW (the
/// HNSW reader has no public vector accessor, and arena reads would
/// require crossing the storage boundary into the worker).
pub type AutoEdgeEnqueue = (brain_core::MemoryId, [f32; brain_embed::VECTOR_DIM]);

/// What the writer pushes into the ExtractorWorker's channel after a
/// successful ENCODE. Text travels inline as an `Arc<str>` so the
/// worker can clone cheaply across cycles without re-reading the
/// row from redb (which would re-cross the metadata lock on the
/// extractor's hot path).
pub type ExtractorEnqueue = (brain_core::MemoryId, std::sync::Arc<str>);

/// What the writer pushes into the TemporalEdgeWorker's channel after
/// a successful ENCODE. The worker uses
/// `(memory_id, space_id, session_id, created_at_unix_nanos)` to look
/// up the predecessor via `MEMORIES_BY_SPACE_TIMELINE_TABLE`, and the
/// inline `vector` to topical-gate the candidate edge (cosine
/// similarity against the predecessor; below the configured floor →
/// drop). The vector is carried inline (matching `AutoEdgeEnqueue`)
/// because the HNSW reader exposes no public per-id vector accessor.
pub type TemporalEdgeEnqueue = (
    brain_core::MemoryId,
    brain_core::SpaceId,
    brain_core::SessionId,
    u64,
    [f32; brain_embed::VECTOR_DIM],
);

/// What the ExtractorWorker pushes into the CausalEdgeWorker's channel
/// post-statement-commit, when the statement's predicate is in the
/// resolved causal whitelist. Only the `StatementId` travels — the
/// CausalEdgeWorker reads the full row + walks the cause-side
/// `STATEMENTS_BY_SUBJECT` index inside its own rtxn. Carrying the
/// statement inline would make the enqueue tuple awkward (variable-size
/// evidence) without saving any redb work on the worker side.
pub type CausalEdgeEnqueue = brain_core::StatementId;

/// Soft vs hard FORGET. Both modes enqueue the cascade — readers must
/// not see a statement at full confidence backed by a memory the user
/// already forgot, even during the soft-grace window.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ForgetCascadeMode {
    Soft,
    Hard,
}

/// Apply vs revert. A committed `Phase::Tombstone(Memory)` enqueues
/// `Apply`; a committed `Phase::RestoreMemory` enqueues `Revert`, which
/// the forget-cascade worker serves by replaying the soft FORGET's undo
/// journal and re-attaching every dependent statement and relation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ForgetCascadeKind {
    Apply,
    Revert,
}

/// What the writer pushes into the ForgetCascadeWorker's channel
/// after a successful `Phase::Tombstone(Memory)` commit.
///
/// Carries the forgotten memory's id + soft/hard mode + apply/revert
/// discriminant + the commit timestamp. The worker uses the
/// timestamp as `now` for the noisy-OR confidence recompute so a
/// cascade running minutes after the FORGET still re-derives against
/// the FORGET wall-clock, not the worker's drain time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ForgetCascadeJob {
    pub memory_id: brain_core::MemoryId,
    pub mode: ForgetCascadeMode,
    pub kind: ForgetCascadeKind,
    pub forgot_at_unix_nanos: u64,
}

/// What the writer pushes into the SchemaMigrationWorker's channel
/// after a successful `Phase::UpsertSchema` commit.
///
/// The worker uses `namespace + new_version` to compute the active
/// predicate set for that schema version and re-flag pre-existing
/// statements that fall outside it. The enqueue timestamp is carried
/// for tracing — the sweep itself reads the namespace's predicate
/// table from its own rtxn, so a sweep running seconds after the
/// upload still observes the committed schema state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SchemaFlagSweepJob {
    pub namespace: String,
    pub new_version: u32,
    pub enqueued_at_unix_nanos: u64,
}

/// Arena slots reserved for this writer but not yet handed out.
struct SlotRun {
    next: u64,
    end: u64,
}

struct ErasureIndexes {
    memory: brain_index::SharedHnsw,
    hype: Arc<RwLock<HypeHnswIndex>>,
    entity: Arc<RwLock<EntityHnswIndex>>,
}

/// Search visibility changes attempted after subject key destruction.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct ErasureIndexEviction {
    /// Memory ids hidden by the memory HNSW tombstone overlay.
    pub memories_tombstoned: usize,
    /// Memories whose HyPE question points were tombstoned.
    pub hype_memories_tombstoned: usize,
    /// Orphaned entities hidden from entity search.
    pub entities_tombstoned: usize,
    /// Per-space graph entries dropped, releasing their copies of the vectors.
    pub space_graphs_dropped: usize,
    /// Space graph caches whose retriever handle was unavailable.
    pub unavailable_space_graphs: usize,
    /// Requested nodes absent from their index, including optional HyPE points.
    pub absent_nodes: usize,
    /// Requested nodes whose index handle was unavailable.
    pub unavailable_nodes: usize,
    /// Tombstone operations refused by an index.
    pub failed_nodes: usize,
}

impl RealWriterHandle {
    /// A writer over `metadata` as the shard store, rooted **beside that
    /// store** and keyed with the in-process fixture key sources.
    ///
    /// Test-only, and two things about it decide whether a write lands:
    ///
    /// - The per-namespace store the writer writes through is opened by
    ///   [`NamespaceStores`] under the shard root, so a test holding only
    ///   `metadata` holds the shard store and **not** the one the write lands
    ///   in. The root is the store's own directory, so an executor built over
    ///   the same `metadata` resolves the same files — a root of this
    ///   writer's own making put the write in a directory nothing else
    ///   opened.
    /// - A keyless store refuses every entity write and every space
    ///   provisioning, so the fixture key sources are attached here. A test
    ///   pairing this writer with an `ExecutorContext` must still share
    ///   **one** resolver with it (`test_support::keyed_executor_for_tests`):
    ///   redb refuses a second open of the same per-namespace file.
    #[doc(hidden)]
    #[must_use]
    pub fn for_tests(metadata: SharedMetadataDb, hnsw_writer: HnswWriter) -> Self {
        let root = metadata
            .path()
            .parent()
            .unwrap_or_else(|| std::path::Path::new("."))
            .to_path_buf();
        Self::new(
            brain_planner::executor::context::NamespaceStores::new(metadata, root)
                .with_key_sources(std::sync::Arc::new(
                    brain_planner::executor::context::FixtureKeySources,
                )),
            hnsw_writer,
        )
    }

    /// A writer whose frame sealing, segment fsync and tip publication run on a
    /// dedicated thread, so a submit needs no Glommio executor.
    ///
    /// A shard calls [`Self::with_glommio_frame_io`] to move that work onto the
    /// reactor's blocking pool instead. Frame and pointer durability are the
    /// same either way.
    #[must_use]
    pub fn new(
        stores: brain_planner::executor::context::NamespaceStores,
        hnsw_writer: HnswWriter,
    ) -> Self {
        Self {
            stores,
            frame_appenders: Arc::new(Mutex::new(HashMap::new())),
            frame_io: submit::FrameIo::Thread,
            frame_lifecycle: FrameLifecycleGate::default(),
            #[cfg(test)]
            frame_commit_pause: Mutex::new(None),
            hnsw_writer: Mutex::new(hnsw_writer),
            erasure_indexes: None,
            memory_lifecycle: Mutex::new(HashSet::new()),
            slots: Mutex::new(SlotRun { next: 1, end: 1 }),
            embedding_model_fp_active: None,
            space_id: SpaceId(Uuid::nil()),
            events: None,
            wal_sink: None,
            auto_edge_tx: None,
            extractor_tx: None,
            temporal_edge_tx: None,
            auto_edge_metrics: None,
            extractor_metrics: None,
            temporal_edge_metrics: None,
            forget_cascade_tx: None,
            forget_cascade_metrics: None,
            schema_flag_sweep_tx: None,
            schema_flag_sweep_metrics: None,
            memory_text_dispatcher: None,
            statement_question_index: None,
            write_idempotency: Arc::new(submit::WriteIdempotencyCache::new()),
            writer_metrics: Arc::new(crate::metrics::WriterMetrics::new()),
            redb_committed_watermark: RedbCommittedWatermark::new(),
        }
    }

    /// Share the per-shard redb-committed-LSN watermark. The shard
    /// constructs one handle and threads the SAME clone into both this
    /// writer (which advances it post-commit) and the snapshot source
    /// (which reads it for `CHECKPOINT_END.durable_lsn`). Without this
    /// call the writer keeps its private default handle — correct in
    /// isolation but invisible to the checkpoint path.
    #[must_use]
    pub fn with_redb_committed_watermark(mut self, watermark: RedbCommittedWatermark) -> Self {
        self.redb_committed_watermark = watermark;
        self
    }

    /// Accessor for the shared redb-committed watermark. Used by
    /// [`Self::submit`] to advance it after commit; exposed for tests.
    #[must_use]
    pub fn redb_committed_watermark(&self) -> &RedbCommittedWatermark {
        &self.redb_committed_watermark
    }

    /// Reserve the next run of arena slots from the store's persisted cursor.
    ///
    /// # Errors
    /// Refuses a store that holds memories no cursor accounts for: handing out
    /// slots from the start of the space would overwrite live memories.
    pub fn open_slot_run(&self) -> Result<(), WriterError> {
        let wtxn = self
            .shared_store()
            .write_txn()
            .map_err(|e| WriterError::Internal(format!("arena slot run: {e:?}")))?;
        let (first, last) = brain_metadata::tables::id_cursor::reserve_arena_slot_run(
            &wtxn,
            brain_metadata::tables::id_cursor::ARENA_SLOT_RUN_LEN,
        )
        .map_err(|e| WriterError::Internal(format!("arena slot run: {e}")))?;
        wtxn.commit()
            .map_err(|e| WriterError::Internal(format!("arena slot run commit: {e:?}")))?;
        let mut run = self.slots.lock();
        run.next = first;
        run.end = last + 1;
        Ok(())
    }

    /// Hand out the next arena slot, reserving a fresh run when this writer's
    /// run is spent. The slot is above every slot the store has assigned under
    /// any tenant, so it holds no live memory.
    fn take_arena_slot(&self) -> Result<u64, WriterError> {
        {
            let mut run = self.slots.lock();
            if run.next < run.end {
                let slot = run.next;
                run.next += 1;
                return Ok(slot);
            }
        }
        self.open_slot_run()?;
        let mut run = self.slots.lock();
        if run.next >= run.end {
            return Err(WriterError::Internal(
                "arena slot space exhausted".to_string(),
            ));
        }
        let slot = run.next;
        run.next += 1;
        Ok(slot)
    }

    /// Bind this writer to the embedding model the shard's arena is
    /// holds. The shard reads it from the arena header at boot and
    /// seeds it here; from then on a vector-bearing write carrying any
    /// other fingerprint is refused. Left unseeded the writer accepts
    /// every fingerprint, which is what a writer with no arena behind
    /// it must do.
    pub fn seed_embedding_model(&mut self, fp: [u8; 16]) {
        self.embedding_model_fp_active = Some(fp);
    }

    /// The embedding model every vector-bearing write to this shard
    /// must carry, or `None` when the writer has no arena behind it.
    #[must_use]
    pub fn embedding_model_fp_active(&self) -> Option<[u8; 16]> {
        self.embedding_model_fp_active
    }

    /// Accessor for the writer-level metric family. Production wires
    /// the shared `Arc<WriterMetrics>` from this getter into the
    /// `/metrics` exposition layer; tests use it to assert hot-path
    /// counters ticked.
    #[must_use]
    pub fn writer_metrics(&self) -> &Arc<crate::metrics::WriterMetrics> {
        &self.writer_metrics
    }

    /// Override the writer-level metric family — production builds
    /// share one `Arc<WriterMetrics>` across the writer and the
    /// `/metrics` HTTP endpoint so a single snapshot covers both.
    #[must_use]
    pub fn with_writer_metrics(mut self, metrics: Arc<crate::metrics::WriterMetrics>) -> Self {
        self.writer_metrics = metrics;
        self
    }

    /// Accessor for the unified write-path idempotency cache.
    /// Used by [`RealWriterHandle::submit`] and exposed for tests + future
    /// admin observability.
    #[must_use]
    pub fn write_idempotency_cache(&self) -> &submit::WriteIdempotencyCache {
        &self.write_idempotency
    }

    /// Replace the idempotency cache. Used by tests that need to drive
    /// the cache's clock to assert TTL behaviour without sleeping.
    #[doc(hidden)]
    #[must_use]
    pub fn with_write_idempotency_cache(
        mut self,
        cache: Arc<submit::WriteIdempotencyCache>,
    ) -> Self {
        self.write_idempotency = cache;
        self
    }

    /// Lookup the durable + hot idempotency cache for a `WriteId`.
    /// Wraps the cache's `lookup_with_hash` so callers don't need to
    /// thread the metadata handle through. Used by the wire handlers'
    /// early-out replay path before they build the full `Write`.
    #[must_use]
    pub fn idempotency_lookup(
        &self,
        write_id: crate::write::WriteId,
        request_hash: Option<[u8; 32]>,
    ) -> submit::CacheLookup {
        self.write_idempotency
            .lookup_with_hash(self.stores.shared(), write_id, request_hash)
    }

    /// The store a write belongs in, chosen by the write's own namespace.
    ///
    /// Every apply phase opens its transaction here, which is what makes a
    /// cross-tenant write unrepresentable rather than merely unlikely. Kept
    /// `pub(crate)` so external code goes through the writer's submit methods
    /// rather than reaching a store directly.
    pub(crate) fn store_for(
        &self,
        namespace: brain_core::NamespaceId,
    ) -> Result<SharedMetadataDb, brain_metadata::MetadataDbError> {
        self.stores.get(namespace)
    }

    /// [`Self::store_for`] for a fixture that holds only this writer.
    ///
    /// Test-only. A writer-only fixture has no `ExecutorContext` to resolve
    /// through, and the shard store it opened holds the namespace registry
    /// and none of the rows its submits wrote.
    ///
    /// # Errors
    /// Propagates a store that will not open.
    #[doc(hidden)]
    pub fn store_for_tests(
        &self,
        namespace: brain_core::NamespaceId,
    ) -> Result<SharedMetadataDb, brain_metadata::MetadataDbError> {
        self.store_for(namespace)
    }

    /// The shard-level store: the namespace registry and anything a boot must
    /// read before it knows which namespaces exist. Never tenant rows.
    #[must_use]
    pub(crate) fn shared_store(&self) -> &SharedMetadataDb {
        self.stores.shared()
    }

    /// Accessor for the optional EventBus. Lets [`submit::submit`]
    /// publish post-commit events to subscribers. `None` when the
    /// writer was constructed without `with_event_bus` (test path).
    #[must_use]
    pub(crate) fn event_bus(&self) -> Option<&Arc<EventBus>> {
        self.events.as_ref()
    }

    /// Accessor for the optional WAL sink. Lets the unified
    /// `submit(Write)` path append durable records before opening
    /// the redb wtxn. `None` when the writer was constructed without
    /// `with_wal_sink` (test path).
    #[must_use]
    pub(crate) fn wal_sink_ref(&self) -> Option<&Arc<dyn wal_sink::WalSink>> {
        self.wal_sink.as_ref()
    }

    /// Lock the HNSW writer for the unified path's side-effect step.
    /// Returns a `MutexGuard` so the caller holds the lock for the
    /// minimum window (single insert / mark_tombstoned).
    pub(crate) fn hnsw_writer_lock(&self) -> parking_lot::MutexGuard<'_, brain_index::Writer> {
        self.hnsw_writer.lock()
    }

    /// Attach the live search indexes reached by subject erasure.
    pub fn set_erasure_indexes(
        &mut self,
        memory: brain_index::SharedHnsw,
        hype: Arc<RwLock<HypeHnswIndex>>,
        entity: Arc<RwLock<EntityHnswIndex>>,
    ) {
        self.erasure_indexes = Some(ErasureIndexes {
            memory,
            hype,
            entity,
        });
    }

    /// Hide erased memories and only orphaned entities from live vector search.
    /// Shared entities with surviving mentions must not be passed here.
    ///
    /// Shared HNSW tombstones hide search hits; its resident plaintext f32 vectors
    /// and index snapshots retain the vectors until a rebuild. Statement-question
    /// points remain because erasure leaves every statement standing: it removes
    /// no evidence, so a statement citing an erased memory keeps its evidence list and stays
    /// current. Hiding one would make a live claim unreachable through the
    /// question bridge while the row store still serves it. The shard separately
    /// drops the erased space's cached graph, if it has one.
    /// Failures are logged and counted: key destruction is already complete.
    pub fn evict_erased_subject_indexes(
        &self,
        memories: &[MemoryId],
        orphaned: &[EntityId],
    ) -> ErasureIndexEviction {
        let mut report = ErasureIndexEviction::default();
        // These parking_lot locks do not poison after a panic.
        {
            let mut writer = self.hnsw_writer.lock();
            for &memory in memories {
                // An id absent from the live graph is still tombstoned: the
                // overlay must hide it if a rebuild or a snapshot restore puts
                // the node back. The absent count records that it was not
                // resident; the tombstoned count records that the overlay now
                // hides it. They are two facts, not one counted twice.
                if let Some(indexes) = &self.erasure_indexes {
                    if !indexes.memory.contains(memory) {
                        report.absent_nodes += 1;
                    }
                }
                match writer.mark_tombstoned(memory) {
                    Ok(()) => report.memories_tombstoned += 1,
                    Err(error) => {
                        report.failed_nodes += 1;
                        tracing::warn!(?memory, %error, "erasure memory tombstone failed");
                    }
                }
            }
        }
        if let Some(indexes) = &self.erasure_indexes {
            {
                let mut hype = indexes.hype.write();
                for &memory in memories {
                    if hype.contains_memory(memory) {
                        hype.mark_memory_tombstoned(memory);
                        report.hype_memories_tombstoned += 1;
                    } else {
                        report.absent_nodes += 1;
                    }
                }
            }
            let mut entity = indexes.entity.write();
            for &id in orphaned {
                if !entity.contains(id) {
                    report.absent_nodes += 1;
                    continue;
                }
                match entity.mark_tombstoned(id) {
                    Ok(()) => report.entities_tombstoned += 1,
                    Err(error) => {
                        report.failed_nodes += 1;
                        tracing::warn!(?id, %error, "erasure entity tombstone failed");
                    }
                }
            }
        } else {
            report.unavailable_nodes = memories.len() + orphaned.len();
        }
        if report.absent_nodes + report.unavailable_nodes + report.failed_nodes > 0 {
            tracing::warn!(
                ?report,
                "erasure index eviction encountered unavailable nodes"
            );
        } else {
            tracing::info!(?report, "erasure index eviction completed");
        }
        report
    }

    #[must_use]
    pub fn with_space_id(mut self, space_id: SpaceId) -> Self {
        self.space_id = space_id;
        self
    }

    /// Seal frames on the Glommio reactor's blocking pool rather than on a
    /// dedicated thread.
    ///
    /// Only a writer running inside a Glommio executor may ask for this: the
    /// pool is reached through the executor's own thread-local, and a submit
    /// from anywhere else would find none.
    #[must_use]
    pub fn with_glommio_frame_io(mut self) -> Self {
        self.frame_io = submit::FrameIo::Glommio;
        self
    }

    /// Wire the change-feed bus. After this call every successful
    /// commit publishes an [`crate::EventEnvelope`] onto the bus.
    #[must_use]
    pub fn with_event_bus(mut self, bus: Arc<EventBus>) -> Self {
        self.events = Some(bus);
        self
    }

    /// Wire the WAL sink. After this call every write op runs the
    /// ordering — WAL append → fsync → redb → indexes →
    /// publish — so a restart can replay the durable log onto a fresh
    /// shard and a subscribe-replay can synthesise the change feed
    /// from segment data.
    #[must_use]
    pub fn with_wal_sink(mut self, sink: Arc<dyn wal_sink::WalSink>) -> Self {
        self.wal_sink = Some(sink);
        self
    }

    /// Wire the AutoEdgeWorker's feed channel. After this call every
    /// successful ENCODE enqueues `(memory_id, vector)` into the
    /// channel post-fsync + post-commit + post-HNSW. Without this call
    /// the enqueue path is a no-op and no auto-derived edges are
    /// produced — used by unit-test fixtures and by builds that have
    /// the worker disabled in config.
    ///
    /// The channel must be bounded; on `Full` the writer logs a warn
    /// and drops the enqueue (encode still succeeds — auto-edges are
    /// best-effort). On `Disconnected` the writer logs at debug and
    /// continues.
    pub fn set_auto_edge_sender(&mut self, sender: flume::Sender<AutoEdgeEnqueue>) {
        self.auto_edge_tx = Some(sender);
    }

    /// Accessor for the auto-edge sender so the encode + batch paths
    /// can call `try_send` without re-borrowing the whole writer.
    pub(super) fn auto_edge_sender(&self) -> Option<&flume::Sender<AutoEdgeEnqueue>> {
        self.auto_edge_tx.as_ref()
    }

    /// Wire the ExtractorWorker's feed channel. After this call every
    /// successful ENCODE enqueues `(memory_id, text)` post-fsync +
    /// post-commit + post-HNSW. Without this call the enqueue path is
    /// a no-op and no auto-extraction happens — used by unit-test
    /// fixtures and by builds that have the worker disabled in
    /// config.
    ///
    /// Channel must be bounded; on `Full` the writer logs a warn and
    /// drops the enqueue (encode still succeeds — extraction is best-
    /// effort). On `Disconnected` the writer logs at debug.
    pub fn set_extractor_sender(&mut self, sender: flume::Sender<ExtractorEnqueue>) {
        self.extractor_tx = Some(sender);
    }

    /// Accessor for the extractor sender so the encode + batch paths
    /// can call `try_send` without re-borrowing the whole writer.
    pub(super) fn extractor_sender(&self) -> Option<&flume::Sender<ExtractorEnqueue>> {
        self.extractor_tx.as_ref()
    }

    /// Install the shared `AutoEdgeMetrics` handle. The same `Arc`
    /// must be threaded to the matching `AutoEdgeWorker` so both
    /// sides see the same counters. Drop counters become visible to
    /// `/metrics` as soon as this is wired.
    pub fn set_auto_edge_metrics(&mut self, metrics: Arc<crate::metrics::AutoEdgeMetrics>) {
        self.auto_edge_metrics = Some(metrics);
    }

    pub(super) fn auto_edge_metrics(&self) -> Option<&Arc<crate::metrics::AutoEdgeMetrics>> {
        self.auto_edge_metrics.as_ref()
    }

    /// Install the shared `ExtractorMetrics` handle. Same semantics
    /// as [`Self::set_auto_edge_metrics`].
    pub fn set_extractor_metrics(&mut self, metrics: Arc<crate::metrics::ExtractorMetrics>) {
        self.extractor_metrics = Some(metrics);
    }

    pub(super) fn extractor_metrics(&self) -> Option<&Arc<crate::metrics::ExtractorMetrics>> {
        self.extractor_metrics.as_ref()
    }

    /// Wire the TemporalEdgeWorker's feed channel. After this call
    /// every successful ENCODE enqueues
    /// `(memory_id, space_id, session_id, created_at_unix_nanos)`
    /// post-commit. Without this call the enqueue path is a no-op
    /// (matches `set_auto_edge_sender`).
    pub fn set_temporal_edge_sender(&mut self, sender: flume::Sender<TemporalEdgeEnqueue>) {
        self.temporal_edge_tx = Some(sender);
    }

    pub(super) fn temporal_edge_sender(&self) -> Option<&flume::Sender<TemporalEdgeEnqueue>> {
        self.temporal_edge_tx.as_ref()
    }

    /// Install the shared `TemporalEdgeMetrics` handle. Same semantics
    /// as [`Self::set_auto_edge_metrics`].
    pub fn set_temporal_edge_metrics(&mut self, metrics: Arc<crate::metrics::TemporalEdgeMetrics>) {
        self.temporal_edge_metrics = Some(metrics);
    }

    pub(super) fn temporal_edge_metrics(
        &self,
    ) -> Option<&Arc<crate::metrics::TemporalEdgeMetrics>> {
        self.temporal_edge_metrics.as_ref()
    }

    /// Wire the ForgetCascadeWorker's feed channel. After this call
    /// every successful `Phase::Tombstone(Memory)` (soft or hard)
    /// enqueues a [`ForgetCascadeJob`] post-commit; the worker drains
    /// the channel and runs the re-derivation / supersede-with-null
    /// cascade against every statement citing the forgotten memory.
    pub fn set_forget_cascade_sender(&mut self, sender: flume::Sender<ForgetCascadeJob>) {
        self.forget_cascade_tx = Some(sender);
    }

    pub(super) fn forget_cascade_sender(&self) -> Option<&flume::Sender<ForgetCascadeJob>> {
        self.forget_cascade_tx.as_ref()
    }

    /// Install the shared `ForgetCascadeMetrics` handle. Production
    /// threads the same `Arc` to the matching `ForgetCascadeWorker` so
    /// the writer's drop counter and the worker's per-cascade counters
    /// surface together.
    pub fn set_forget_cascade_metrics(
        &mut self,
        metrics: Arc<crate::metrics::ForgetCascadeMetrics>,
    ) {
        self.forget_cascade_metrics = Some(metrics);
    }

    pub(super) fn forget_cascade_metrics(
        &self,
    ) -> Option<&Arc<crate::metrics::ForgetCascadeMetrics>> {
        self.forget_cascade_metrics.as_ref()
    }

    /// Wire the SchemaMigrationWorker's feed channel. After this call
    /// every successful `Phase::UpsertSchema` enqueues a
    /// [`SchemaFlagSweepJob`] post-commit; the worker drains the channel
    /// and re-aligns the `OUTSIDE_ACTIVE_SCHEMA` flag bit across the
    /// namespace's statements against the just-committed schema
    /// vocabulary. Without this signal the upload commit stays fast
    /// but no sweep ever runs — pre-existing rows keep their stale
    /// flag bit until the next sweep (admin-triggered or worker-
    /// periodic).
    pub fn set_schema_flag_sweep_sender(&mut self, sender: flume::Sender<SchemaFlagSweepJob>) {
        self.schema_flag_sweep_tx = Some(sender);
    }

    pub(super) fn schema_flag_sweep_sender(&self) -> Option<&flume::Sender<SchemaFlagSweepJob>> {
        self.schema_flag_sweep_tx.as_ref()
    }

    /// Install the shared `SchemaMigrationMetrics` handle. Production
    /// threads the same `Arc` to the matching `SchemaMigrationWorker`
    /// so the writer's drop counter and the worker's per-sweep counters
    /// surface together.
    pub fn set_schema_flag_sweep_metrics(
        &mut self,
        metrics: Arc<crate::metrics::SchemaMigrationMetrics>,
    ) {
        self.schema_flag_sweep_metrics = Some(metrics);
    }

    pub(super) fn schema_flag_sweep_metrics(
        &self,
    ) -> Option<&Arc<crate::metrics::SchemaMigrationMetrics>> {
        self.schema_flag_sweep_metrics.as_ref()
    }

    /// Install the memory text dispatcher. After this call, every
    /// successful ENCODE (single-op or TXN batch) enqueues a
    /// `MemoryTextOp::Upsert` to the dispatcher so the lexical
    /// indexer worker picks it up. Without this call the writer
    /// skips lexical dispatch — used by tests that don't open
    /// tantivy.
    pub fn set_memory_text_dispatcher(
        &mut self,
        dispatcher: Arc<crate::index::text_indexer::MemoryTextDispatcher>,
    ) {
        self.memory_text_dispatcher = Some(dispatcher);
    }

    /// Share the per-shard question-bridge pool. After this call a
    /// committed `Phase::Tombstone(Statement)` tombstones the
    /// statement's question points in this pool. Without it the phase
    /// leaves the pool untouched and a retired statement keeps its
    /// probe slots until the next rebuild.
    pub fn set_statement_question_index(&mut self, index: Arc<RwLock<StatementQuestionHnswIndex>>) {
        self.statement_question_index = Some(index);
    }

    /// Retire every question-bridge point owned by `statement_id`. A statement
    /// that stops being current stops being a probe target. A statement that
    /// owns no question points, and a writer with no question-bridge pool
    /// behind it, are both no-ops.
    pub(crate) fn retire_statement_question_points(&self, statement_id: brain_core::StatementId) {
        if let Some(index) = &self.statement_question_index {
            index.write().mark_statement_tombstoned(statement_id);
        }
    }
}

impl WriterHandle for RealWriterHandle {
    fn reserve_memory_id<'a>(
        &'a self,
        namespace: NamespaceId,
    ) -> Pin<Box<dyn Future<Output = Result<MemoryId, WriterError>> + 'a>> {
        Box::pin(async move {
            let slot = self.take_arena_slot()?;
            // The version a slot's next occupant carries is read from the store
            // that holds `namespace`'s rows, because that is the one store a
            // retirement can commit in: it commits in the same transaction that
            // removes the memory row it retires, and that row is
            // namespace-local. The shard-level store holds no memory row, so
            // every slot reads there as having no retired occupant and this
            // mint would re-issue the identifier the slot's previous occupant
            // still answers to.
            //
            // A slot the namespace still holds a memory at is refused rather
            // than minted, so the cursor handing out a live slot surfaces here
            // instead of overwriting that memory's identity.
            let version: u32 = {
                let store = self.store_for(namespace).map_err(|e| {
                    WriterError::Internal(format!("reserve slot version store: {e}"))
                })?;
                let rtxn = store
                    .read_txn()
                    .map_err(|e| WriterError::Internal(format!("reserve slot ver read: {e:?}")))?;
                brain_metadata::tables::slot_version::version_for_next_occupant(
                    &rtxn, namespace, slot,
                )
                .map_err(|e| WriterError::Internal(format!("reserve slot version: {e}")))?
            };
            Ok(MemoryId::pack(namespace.raw(), slot, version))
        })
    }

    fn space_id(&self) -> SpaceId {
        self.space_id
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    /// `WriterHandle` entry point used by the `EXTRACT_BACKFILL` admin
    /// op. Operators call this to replay an existing memory through the
    /// extractor pipeline (e.g. after declaring a new schema or
    /// enabling a previously-disabled extractor).
    ///
    /// The encode-time post-commit enqueue goes through
    /// `try_enqueue_extractor` instead — it lives outside the trait
    /// because the submit pipeline doesn't go through the
    /// `WriterHandle` indirection. Both ultimately push onto the same
    /// `flume::Sender<ExtractorEnqueue>` channel (`extractor_sender`).
    fn enqueue_for_extraction(&self, memory_id: MemoryId, text: &str) -> bool {
        let Some(sender) = self.extractor_sender() else {
            return false;
        };
        let payload: ExtractorEnqueue = (memory_id, std::sync::Arc::from(text));
        match sender.try_send(payload) {
            Ok(()) => true,
            Err(flume::TrySendError::Full(_)) => {
                tracing::warn!(
                    memory_id = ?memory_id,
                    "extract_backfill: extractor channel full; dropping enqueue"
                );
                false
            }
            Err(flume::TrySendError::Disconnected(_)) => {
                tracing::debug!(
                    memory_id = ?memory_id,
                    "extract_backfill: extractor worker disconnected"
                );
                false
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Handler modules — one per cognitive op handler.
// ---------------------------------------------------------------------------

pub mod extractor_writes;
mod reclaim;
pub mod submit;
pub mod wal_map;
pub mod wal_sink;

pub use wal_sink::{
    channel_wal_sink, channel_wal_sink_with_capacity, ChannelWalSink, FailingWalSink, NoopWalSink,
    RecordingWalSink, WalAppendMessage, WalSink, WalSinkError, DEFAULT_WAL_DRAIN_CAPACITY,
};

// ---------------------------------------------------------------------------
// Helpers.
// ---------------------------------------------------------------------------

/// Enqueue `(memory_id, vector)` onto the AutoEdgeWorker channel if
/// one is wired. Non-blocking; full channel logs a warn and drops
/// (encode succeeds without auto-edges). Disconnected channel logs at
/// debug. This is the single enqueue point both the single-encode and
/// TXN batch paths route through.
pub(crate) fn try_enqueue_auto_edge(
    writer: &RealWriterHandle,
    memory_id: MemoryId,
    vector: &[f32; brain_embed::VECTOR_DIM],
) -> bool {
    let Some(sender) = writer.auto_edge_sender() else {
        return false;
    };
    match sender.try_send((memory_id, *vector)) {
        Ok(()) => {
            tracing::trace!(
                memory_id = ?memory_id,
                "auto_edge enqueue"
            );
            true
        }
        Err(flume::TrySendError::Full(_)) => {
            if let Some(m) = writer.auto_edge_metrics() {
                m.inc_drop();
            }
            tracing::warn!(
                memory_id = ?memory_id,
                "auto_edge channel full; dropping enqueue"
            );
            false
        }
        Err(flume::TrySendError::Disconnected(_)) => {
            tracing::debug!(
                memory_id = ?memory_id,
                "auto_edge worker disconnected; encode continues"
            );
            false
        }
    }
}

/// Enqueue `(memory_id, space_id, session_id, created_at_unix_nanos)`
/// onto the TemporalEdgeWorker channel if one is wired. Mirrors
/// [`try_enqueue_auto_edge`] semantics — full channel drops with a
/// counter bump; disconnected logs at debug.
pub(crate) fn try_enqueue_temporal_edge(
    writer: &RealWriterHandle,
    memory_id: MemoryId,
    space_id: brain_core::SpaceId,
    session_id: brain_core::SessionId,
    created_at_unix_nanos: u64,
    vector: &[f32; brain_embed::VECTOR_DIM],
) -> bool {
    let Some(sender) = writer.temporal_edge_sender() else {
        return false;
    };
    let payload: TemporalEdgeEnqueue = (
        memory_id,
        space_id,
        session_id,
        created_at_unix_nanos,
        *vector,
    );
    match sender.try_send(payload) {
        Ok(()) => {
            tracing::trace!(memory_id = ?memory_id, "temporal_edge enqueue");
            true
        }
        Err(flume::TrySendError::Full(_)) => {
            if let Some(m) = writer.temporal_edge_metrics() {
                m.inc_drop();
            }
            tracing::warn!(
                memory_id = ?memory_id,
                "temporal_edge channel full; dropping enqueue"
            );
            false
        }
        Err(flume::TrySendError::Disconnected(_)) => {
            tracing::debug!(
                memory_id = ?memory_id,
                "temporal_edge worker disconnected; encode continues"
            );
            false
        }
    }
}

/// Submit-path post-commit helper. Sends a low-latency *wakeup hint*
/// onto the ExtractorWorker channel if one is wired.
///
/// This is NOT the durable source of truth for extraction work — the
/// memory is durably enqueued in `EXTRACTION_QUEUE_TABLE` inside the
/// same redb txn that wrote the memory row (`apply_upsert_memory`), so
/// a crash, restart, or full/dropped channel never loses the work. The
/// flume send here only wakes the worker sooner than its interval tick;
/// the worker reads its actual work list from the durable table. A
/// full channel therefore drops harmlessly (logged + counted), and a
/// disconnected channel logs at debug.
///
/// The admin path (`EXTRACT_BACKFILL` op) uses
/// [`WriterHandle::enqueue_for_extraction`] instead — same
/// destination channel, different caller surface (trait method vs
/// free function) because the submit pipeline doesn't go through the
/// `WriterHandle` indirection.
pub(crate) fn try_enqueue_extractor(
    writer: &RealWriterHandle,
    memory_id: MemoryId,
    text: &str,
) -> bool {
    let Some(sender) = writer.extractor_sender() else {
        tracing::info!(
            target: "brain_debug::extractor",
            memory_id = ?memory_id,
            sender_present = false,
            send_result = "no_sender",
            "try_enqueue_extractor: no sender wired on writer",
        );
        return false;
    };
    let payload: ExtractorEnqueue = (memory_id, std::sync::Arc::from(text));
    match sender.try_send(payload) {
        Ok(()) => {
            tracing::info!(
                target: "brain_debug::extractor",
                memory_id = ?memory_id,
                sender_present = true,
                send_result = "ok",
                receiver_count = sender.receiver_count(),
                "try_enqueue_extractor: enqueued",
            );
            true
        }
        Err(flume::TrySendError::Full(_)) => {
            if let Some(m) = writer.extractor_metrics() {
                m.inc_drop();
            }
            tracing::warn!(
                target: "brain_debug::extractor",
                memory_id = ?memory_id,
                sender_present = true,
                send_result = "full",
                "extractor channel full; dropping enqueue"
            );
            false
        }
        Err(flume::TrySendError::Disconnected(_)) => {
            tracing::warn!(
                target: "brain_debug::extractor",
                memory_id = ?memory_id,
                sender_present = true,
                send_result = "disconnected",
                "try_enqueue_extractor: receiver dropped — worker not listening",
            );
            false
        }
    }
}

/// Submit-path post-commit helper. Enqueues a [`ForgetCascadeJob`] onto
/// the ForgetCascadeWorker channel if one is wired. Non-blocking; a
/// full channel logs a warn and drops (FORGET still succeeds — readers
/// will see a stale-confidence statement until a later cascade catches
/// up). Disconnected channel logs at debug. The single enqueue point
/// for both single-op FORGET and TXN batch paths.
pub(crate) fn try_enqueue_forget_cascade(writer: &RealWriterHandle, job: ForgetCascadeJob) -> bool {
    let Some(sender) = writer.forget_cascade_sender() else {
        return false;
    };
    match sender.try_send(job) {
        Ok(()) => {
            tracing::trace!(
                memory_id = ?job.memory_id,
                mode = ?job.mode,
                "forget_cascade enqueue"
            );
            true
        }
        Err(flume::TrySendError::Full(_)) => {
            if let Some(m) = writer.forget_cascade_metrics() {
                m.inc_drop();
            }
            tracing::warn!(
                memory_id = ?job.memory_id,
                "forget_cascade channel full; dropping enqueue — statements citing this memory may remain at stale confidence until a manual re-trigger"
            );
            false
        }
        Err(flume::TrySendError::Disconnected(_)) => {
            tracing::debug!(
                memory_id = ?job.memory_id,
                "forget_cascade worker disconnected; FORGET continues"
            );
            false
        }
    }
}

/// Submit-path post-commit helper. Enqueues a [`SchemaFlagSweepJob`]
/// onto the SchemaMigrationWorker channel if one is wired. Non-blocking;
/// a full channel logs a warn and drops (the upload still succeeds —
/// pre-existing statements just keep their stale flag bit until a
/// later sweep catches up). Disconnected channel logs at debug. The
/// single enqueue point for both single-op and TXN batch
/// `Phase::UpsertSchema` paths.
pub(crate) fn try_enqueue_schema_flag_sweep(
    writer: &RealWriterHandle,
    job: SchemaFlagSweepJob,
) -> bool {
    let Some(sender) = writer.schema_flag_sweep_sender() else {
        return false;
    };
    let namespace = job.namespace.clone();
    let new_version = job.new_version;
    match sender.try_send(job) {
        Ok(()) => {
            tracing::trace!(
                namespace = %namespace,
                new_version,
                "schema_flag_sweep enqueue"
            );
            true
        }
        Err(flume::TrySendError::Full(_)) => {
            if let Some(m) = writer.schema_flag_sweep_metrics() {
                m.inc_drop();
            }
            tracing::warn!(
                namespace = %namespace,
                new_version,
                "schema_flag_sweep channel full; dropping enqueue — pre-existing statements may keep a stale OUTSIDE_ACTIVE_SCHEMA flag until a later sweep"
            );
            false
        }
        Err(flume::TrySendError::Disconnected(_)) => {
            tracing::debug!(
                namespace = %namespace,
                new_version,
                "schema_flag_sweep worker disconnected; SCHEMA_UPLOAD continues"
            );
            false
        }
    }
}

#[cfg(test)]
mod cursor_tests {
    use super::*;
    use brain_core::{MemoryKind, NamespaceId, SessionId};
    use brain_metadata::tables::memory::{MemoryMetadata, MEMORIES_TABLE};
    use brain_metadata::tables::slot_version::{retire_slot, SLOT_VERSIONS_TABLE};
    use brain_planner::WriterHandle;
    use futures_lite::future::block_on;

    fn writer(metadata: brain_planner::SharedMetadataDb) -> RealWriterHandle {
        let (_shared, hnsw_writer) =
            brain_index::SharedHnsw::new(brain_index::IndexParams::default_v1()).unwrap();
        RealWriterHandle::for_tests(metadata, hnsw_writer)
    }

    fn put_memory(db: &brain_metadata::MetadataDb, id: MemoryId) {
        let memory = MemoryMetadata::new_active(
            id,
            id.namespace(),
            brain_core::SpaceId::NIL,
            SessionId(0),
            id.slot(),
            id.version(),
            None,
            brain_core::TrustTier::Observed,
            MemoryKind::Episodic,
            [0; 16],
            0.5,
            1,
            1_700_000_000_000,
        );
        let txn = db.write_txn().unwrap();
        let memory_key = memory.memory_id_bytes;
        txn.open_table(MEMORIES_TABLE)
            .unwrap()
            .insert(&memory_key, memory)
            .unwrap();
        txn.commit().unwrap();
    }

    #[test]
    fn a_restarted_writer_never_re_issues_an_arena_slot() {
        let tempdir = tempfile::tempdir().unwrap();
        let metadata: brain_planner::SharedMetadataDb = std::sync::Arc::new(
            brain_metadata::MetadataDb::open(tempdir.path().join("metadata.redb")).unwrap(),
        );
        let a = writer(metadata.clone());
        a.open_slot_run().unwrap();
        let ids: Vec<_> = (0..3)
            .map(|_| block_on(a.reserve_memory_id(NamespaceId::from(1))).unwrap())
            .collect();
        for id in ids.iter().copied() {
            put_memory(&metadata, id);
        }
        let reclaimed = *ids.iter().max_by_key(|id| id.slot()).unwrap();
        let txn = metadata.write_txn().unwrap();
        txn.open_table(MEMORIES_TABLE)
            .unwrap()
            .remove(&reclaimed.to_be_bytes())
            .unwrap();
        {
            let mut versions = txn.open_table(SLOT_VERSIONS_TABLE).unwrap();
            retire_slot(&mut versions, reclaimed.slot(), reclaimed.version()).unwrap();
        }
        txn.commit().unwrap();
        drop(a);
        let b = writer(metadata.clone());
        b.open_slot_run().unwrap();
        let next = block_on(b.reserve_memory_id(NamespaceId::from(1))).unwrap();
        assert!(next.slot() > ids.iter().map(|id| id.slot()).max().unwrap());
        assert!(ids.iter().all(|id| *id != next));
    }

    /// Arena slots are unique across every tenant the store serves, so a
    /// restart must resume above the highest slot the store has assigned —
    /// not above the highest slot of whichever tenant happens to sort last.
    /// A slot re-issued under one tenant while another still holds it
    /// overwrites that tenant's memory.
    #[test]
    fn a_restart_never_re_issues_a_slot_another_namespace_holds() {
        let tempdir = tempfile::tempdir().unwrap();
        let metadata: brain_planner::SharedMetadataDb = std::sync::Arc::new(
            brain_metadata::MetadataDb::open(tempdir.path().join("metadata.redb")).unwrap(),
        );
        let a = writer(metadata.clone());
        a.open_slot_run().unwrap();
        // The tenant that sorts last takes the lowest slot, so the last row in
        // the table is the one that has assigned the least.
        let trailing = block_on(a.reserve_memory_id(NamespaceId::from(9))).unwrap();
        put_memory(&metadata, trailing);
        let leading: Vec<_> = (0..40)
            .map(|_| block_on(a.reserve_memory_id(NamespaceId::from(1))).unwrap())
            .collect();
        for id in leading.iter().copied() {
            put_memory(&metadata, id);
        }
        let highest = leading.iter().map(|id| id.slot()).max().unwrap();
        assert!(
            highest > trailing.slot(),
            "the trailing tenant must hold the lower slot"
        );
        drop(a);

        let b = writer(metadata.clone());
        b.open_slot_run().unwrap();
        let next = block_on(b.reserve_memory_id(NamespaceId::from(9))).unwrap();
        assert!(
            next.slot() > highest,
            "resumed at slot {} which another tenant already holds (highest assigned {highest})",
            next.slot(),
        );
    }

    #[test]
    fn an_exhausted_run_refills_without_repeating_a_slot() {
        let tempdir = tempfile::tempdir().unwrap();
        let metadata: brain_planner::SharedMetadataDb = std::sync::Arc::new(
            brain_metadata::MetadataDb::open(tempdir.path().join("metadata.redb")).unwrap(),
        );
        let w = writer(metadata);
        let slots: Vec<_> = (0..brain_metadata::tables::id_cursor::ARENA_SLOT_RUN_LEN + 5)
            .map(|_| {
                block_on(w.reserve_memory_id(NamespaceId::from(1)))
                    .unwrap()
                    .slot()
            })
            .collect();
        assert!(slots.windows(2).all(|pair| pair[0] < pair[1]));
    }

    /// Point the shard's arena cursor so the next run opens at `slot`, letting
    /// a test plant rows at the slot the next mint will land on.
    ///
    /// The cursor stays in the shard store, which is the one thing about this
    /// area's placement that is deliberate: a slot is unique across every
    /// tenant the shard serves. The witness is written alongside it, because a
    /// cursor present without one is a store that is about to be refused.
    fn seed_next_slot(shared: &brain_metadata::MetadataDb, slot: u64) {
        use brain_metadata::tables::id_cursor::{
            ARENA_SLOT_CURSOR_TABLE, ARENA_SLOT_CURSOR_WITNESS_TABLE,
        };
        let mark = slot - 1;
        let txn = shared.write_txn().unwrap();
        txn.open_table(ARENA_SLOT_CURSOR_TABLE)
            .unwrap()
            .insert(&(), &mark)
            .unwrap();
        txn.open_table(ARENA_SLOT_CURSOR_WITNESS_TABLE)
            .unwrap()
            .insert(&(), &mark)
            .unwrap();
        txn.commit().unwrap();
    }

    /// The reclaim worker retires a vacated slot in the store it removed the
    /// memory row from — the store that holds the namespace's rows. The minter
    /// must read that same store, and this asserts it directly rather than
    /// inferring it from a version number: the retirement is written to the
    /// namespace store only, and the version the minter hands out is the one
    /// standing there.
    #[test]
    fn the_minter_reads_the_store_the_reclaim_worker_writes() {
        let tempdir = tempfile::tempdir().unwrap();
        let metadata: brain_planner::SharedMetadataDb = std::sync::Arc::new(
            brain_metadata::MetadataDb::open(tempdir.path().join("metadata.redb")).unwrap(),
        );
        let w = writer(metadata.clone());
        let namespace = NamespaceId::from(1);
        let slot = 4096u64;
        seed_next_slot(&metadata, slot);

        {
            let ns_store = w.store_for_tests(namespace).unwrap();
            let txn = ns_store.write_txn().unwrap();
            {
                let mut versions = txn.open_table(SLOT_VERSIONS_TABLE).unwrap();
                retire_slot(&mut versions, slot, 7).unwrap();
            }
            txn.commit().unwrap();
        }

        w.open_slot_run().unwrap();
        let minted = block_on(w.reserve_memory_id(namespace)).unwrap();
        assert_eq!(minted.slot(), slot);
        assert_eq!(
            minted.version(),
            8,
            "the mint must carry the retirement the worker wrote in the \
             namespace store, not the version a fresh slot would get",
        );
    }

    /// The shard-level store is not a home for this table. A retirement
    /// planted there reaches nothing, so the namespace store is the single
    /// authority rather than one of two that can disagree about a slot.
    #[test]
    fn a_retirement_in_the_shard_store_does_not_reach_the_minter() {
        let tempdir = tempfile::tempdir().unwrap();
        let metadata: brain_planner::SharedMetadataDb = std::sync::Arc::new(
            brain_metadata::MetadataDb::open(tempdir.path().join("metadata.redb")).unwrap(),
        );
        let w = writer(metadata.clone());
        let namespace = NamespaceId::from(1);
        let slot = 4096u64;
        seed_next_slot(&metadata, slot);

        {
            let txn = metadata.write_txn().unwrap();
            {
                let mut versions = txn.open_table(SLOT_VERSIONS_TABLE).unwrap();
                retire_slot(&mut versions, slot, 7).unwrap();
            }
            txn.commit().unwrap();
        }

        w.open_slot_run().unwrap();
        let minted = block_on(w.reserve_memory_id(namespace)).unwrap();
        assert_eq!(minted.slot(), slot);
        assert_eq!(
            minted.version(),
            1,
            "a slot version in the shard store must not decide a mint; the \
             store that holds the memory rows is the only authority",
        );
    }

    /// A slot the namespace still holds a memory at is refused rather than
    /// minted over.
    ///
    /// This is the state a lost arena cursor produces, and the shard store
    /// cannot detect it: the rows that prove the slot is taken are the memories
    /// themselves, and they are in the namespace store. Reading the slot
    /// version there is what puts the refusal within reach.
    #[test]
    fn the_minter_refuses_a_slot_its_namespace_still_holds() {
        let tempdir = tempfile::tempdir().unwrap();
        let metadata: brain_planner::SharedMetadataDb = std::sync::Arc::new(
            brain_metadata::MetadataDb::open(tempdir.path().join("metadata.redb")).unwrap(),
        );
        let w = writer(metadata.clone());
        let namespace = NamespaceId::from(1);
        let slot = 4096u64;
        seed_next_slot(&metadata, slot);

        {
            let ns_store = w.store_for_tests(namespace).unwrap();
            put_memory(&ns_store, MemoryId::pack(namespace.raw(), slot, 1));
        }

        w.open_slot_run().unwrap();
        assert!(
            block_on(w.reserve_memory_id(namespace)).is_err(),
            "minting onto a slot the namespace still holds would hand out an \
             identifier that already names a live memory",
        );
    }
}

impl RealWriterHandle {
    /// Runs one frame reclaim discovery job on the writer's blocking executor.
    pub async fn run_frame_reclaim_discovery<T, F>(&self, job: F) -> Result<T, WriterError>
    where
        T: Send + 'static,
        F: FnOnce() -> T + Send + 'static,
    {
        let span = tracing::Span::current();
        self.frame_io.run(move || Ok(span.in_scope(job))).await
    }

    /// Waits for all writes in this space to resolve and closes its appender.
    /// The caller retains the returned guard through reclamation and retirement.
    pub async fn frame_reclaim_pass(
        &self,
        namespace: NamespaceId,
        space: SpaceId,
    ) -> FramePassGuard {
        let guard = self.frame_lifecycle.pass(namespace, space).await;
        self.frame_appenders.lock().remove(&(namespace, space));
        guard
    }
}

#[cfg(test)]
mod frame_gate_tests {
    use super::*;
    use futures_lite::future::poll_once;

    #[tokio::test]
    async fn waiting_pass_precedes_new_writes_and_waits_for_all_existing_writes() {
        let gate = FrameLifecycleGate::default();
        let namespace = NamespaceId::SYSTEM;
        let space = SpaceId::new();
        let first = gate.write(namespace, space).await;
        let second = gate.write(namespace, space).await;
        let mut pass = Box::pin(gate.pass(namespace, space));
        assert!(poll_once(pass.as_mut()).await.is_none());
        let mut newcomer = Box::pin(gate.write(namespace, space));
        assert!(poll_once(newcomer.as_mut()).await.is_none());
        drop(first);
        assert!(poll_once(pass.as_mut()).await.is_none());
        drop(second);
        assert!(poll_once(newcomer.as_mut()).await.is_none());
        let exclusive = pass.await;
        assert!(poll_once(newcomer.as_mut()).await.is_none());
        drop(exclusive);
        let _write = newcomer.await;
    }

    #[tokio::test]
    async fn cancelled_pass_releases_its_waiting_reservation() {
        let gate = FrameLifecycleGate::default();
        let namespace = NamespaceId::SYSTEM;
        let space = SpaceId::new();
        let _write = gate.write(namespace, space).await;
        let mut pass = Box::pin(gate.pass(namespace, space));
        assert!(poll_once(pass.as_mut()).await.is_none());
        drop(pass);
        let mut newcomer = Box::pin(gate.write(namespace, space));
        assert!(poll_once(newcomer.as_mut()).await.is_some());
    }

    #[tokio::test]
    async fn blocking_append_owner_keeps_a_cancelled_write_inside_the_gate() {
        let gate = FrameLifecycleGate::default();
        let namespace = NamespaceId::SYSTEM;
        let space = SpaceId::new();
        let submit = gate.write(namespace, space).await;
        let blocking_append = submit.clone();
        drop(submit);
        let mut pass = Box::pin(gate.pass(namespace, space));
        assert!(poll_once(pass.as_mut()).await.is_none());
        drop(blocking_append);
        let _pass = pass.await;
    }
}
