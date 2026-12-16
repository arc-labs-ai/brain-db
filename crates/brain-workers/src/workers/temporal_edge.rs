//! TemporalEdgeWorker — derives `FollowedBy` substrate edges by
//! walking the per-space timeline index after every ENCODE.
//!
//! ## Why this exists
//!
//! Real spaces stream observations in order. Each new memory almost
//! always *follows* a previous one in a narrative sense — but until
//! this worker landed every `FollowedBy` edge had to be hand-attached
//! by the caller via `--edge followed_by:<prev_id>`. The
//! AutoEdgeWorker covers similarity; this covers narrative adjacency.
//!
//! ## Flow
//!
//! 1. The writer's ENCODE handler pushes
//!    `(memory_id, space_id, session_id, created_at_unix_nanos)`
//!    into a per-shard `flume::Sender` after redb commit. Non-blocking;
//!    full channel drops with a counter bump.
//! 2. The worker drains the receiver in bounded batches when work arrives. For each enqueue it walks
//!    `MEMORIES_BY_SPACE_TIMELINE_TABLE` backwards from the new
//!    memory's timestamp to find the predecessor in the same space +
//!    context, computes a linear-decay weight from the gap, and writes
//!    a `FollowedBy` edge from predecessor → new memory.
//! 3. The worker builds a single `Write { phases: Vec<Phase::Link> }`
//!    and calls `RealWriterHandle::submit`. The unified write path
//!    WALs every edge, commits the redb rows, and publishes
//!    `EdgeAdded(AUTO_DERIVED, derived_by=TEMPORAL_WORKER)` envelopes
//!    via the subscribe bus — subscribe replay sees derived edges
//!    alongside explicit ones.
//!
//! ## What's *not* in scope
//!
//! - Cross-space edges (different space_id → no edge).
//! - Cross-session by default (`cross_session = true` knob to opt in).
//! - Multi-strand temporal threading. If three memories arrive in
//!   rapid succession this worker builds a chain, not a fan.
//! - Backfilling existing memories. Migration is for the timeline
//!   index itself; this worker only writes from live enqueues.

use redb::ReadableTable;
use std::collections::HashMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use brain_core::{
    EdgeKind, EdgeKindRef, MemoryId, MemoryKind, NamespaceId, NodeRef, SessionId, SpaceId,
};
use brain_metadata::tables::edge::{derived_by, origin, zero_disambiguator, EdgeKey};
use brain_metadata::tables::memory::{
    space_timeline_created_at, space_timeline_memory_id, space_timeline_prefix_space,
    space_timeline_prefix_space_time, space_timeline_session_id, MEMORIES_BY_SPACE_TIMELINE_TABLE,
    MEMORIES_TABLE, SPACE_TIMELINE_KEY_LEN,
};
use brain_ops::{
    EventEnvelope, Phase, RealWriterHandle, TemporalEdgeEnqueue, TemporalEdgeMetrics,
    TemporalSkipReason, Write, WriteId,
};
use brain_protocol::shared::enums::{
    EventType, StageKind, StageOutcome, StagePayload, StageTemporalEdgePayload,
};
use tracing::{trace, warn};

use super::{load_memory_scope, Scope};
use crate::config::{WorkerConfig, WorkerKind};
use crate::context::WorkerContext;
use crate::error::WorkerError;
use crate::worker::Worker;

/// Knobs that don't fit `WorkerConfig`'s generic shape. Defaults match
/// `plans/temporal-edge-worker-impl.md`.
#[derive(Clone, Copy, Debug)]
pub struct TemporalEdgeKnobs {
    /// Maximum gap (in seconds) for a candidate predecessor to
    /// produce a `FollowedBy` edge.
    pub window_seconds: u64,
    /// Hard floor on the decay-weight curve. Edges below this don't
    /// get written; keeps the table from filling with near-zero
    /// weight rows.
    pub weight_min: f32,
    /// Allow `FollowedBy` across session boundaries. Defaults to
    /// `false` — most narratives are scoped to a single session.
    pub cross_session: bool,
    /// Minimum cosine similarity between the new memory and its
    /// candidate predecessor for the edge to be written.
    ///
    /// Without this filter, every in-window successor receives a
    /// `FollowedBy` edge regardless of content — "I had lunch" then
    /// "deployed to prod" would link despite zero shared topic.
    ///
    /// Strict (≥0.5): tight thematic chains; the space's narrative
    /// stays on-topic. Loose (~0.3): broader narrative; cross-topic
    /// adjacency captured. 0.4 is the operator-tunable middle.
    pub topical_threshold: f32,
}

/// Maximum gap between two memories for the later one to be linked as
/// `FollowedBy` the earlier. 30 minutes, not 5: a single conversational
/// session has natural pauses — the space reads a doc, the human steps
/// away — and a 5-minute window slices that one session into
/// disconnected fragments, breaking the narrative chain the retriever
/// walks. 30 minutes keeps a session's turns linked while still cutting
/// the thread between genuinely separate sittings.
pub const DEFAULT_WINDOW_SECONDS: u64 = 1800;
pub const DEFAULT_WEIGHT_MIN: f32 = 0.1;
pub const DEFAULT_CROSS_SESSION: bool = false;
pub const DEFAULT_TEMPORAL_EDGE_TOPICAL_THRESHOLD: f32 = 0.4;

impl Default for TemporalEdgeKnobs {
    fn default() -> Self {
        Self {
            window_seconds: DEFAULT_WINDOW_SECONDS,
            weight_min: DEFAULT_WEIGHT_MIN,
            cross_session: DEFAULT_CROSS_SESSION,
            topical_threshold: DEFAULT_TEMPORAL_EDGE_TOPICAL_THRESHOLD,
        }
    }
}

/// Cosine similarity between two equal-length f32 vectors. Returns
/// `None` when either magnitude is effectively zero — callers treat
/// that as "no topical signal" and skip the gate rather than writing a
/// NaN-weighted edge. Kept in this module (rather than only in tests)
/// so the gate can swap to a direct vector path if HNSW gains a
/// per-id vector accessor.
#[cfg(test)]
fn cosine_similarity(a: &[f32], b: &[f32]) -> Option<f32> {
    debug_assert_eq!(a.len(), b.len());
    let mut dot = 0.0_f32;
    let mut na = 0.0_f32;
    let mut nb = 0.0_f32;
    for (x, y) in a.iter().zip(b.iter()) {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    if na <= f32::EPSILON || nb <= f32::EPSILON {
        return None;
    }
    let denom = (na.sqrt()) * (nb.sqrt());
    if denom <= f32::EPSILON {
        return None;
    }
    let cos = dot / denom;
    if cos.is_finite() {
        Some(cos.clamp(-1.0, 1.0))
    } else {
        None
    }
}

pub struct TemporalEdgeWorker {
    config: WorkerConfig,
    knobs: TemporalEdgeKnobs,
    queue: crate::worker::ReadyQueue<TemporalEdgeEnqueue>,
    metrics: Arc<TemporalEdgeMetrics>,
}

impl TemporalEdgeWorker {
    #[must_use]
    pub fn new(queue: flume::Receiver<TemporalEdgeEnqueue>) -> Self {
        Self {
            config: WorkerConfig::defaults_for(WorkerKind::TemporalEdge),
            knobs: TemporalEdgeKnobs::default(),
            queue: crate::worker::ReadyQueue::new(queue),
            metrics: Arc::new(TemporalEdgeMetrics::new()),
        }
    }

    #[must_use]
    pub fn with_metrics(mut self, metrics: Arc<TemporalEdgeMetrics>) -> Self {
        self.metrics = metrics;
        self
    }

    #[must_use]
    pub fn metrics(&self) -> Arc<TemporalEdgeMetrics> {
        self.metrics.clone()
    }

    #[must_use]
    pub fn with_config(mut self, config: WorkerConfig) -> Self {
        self.config = config;
        self
    }

    #[must_use]
    pub fn with_knobs(mut self, knobs: TemporalEdgeKnobs) -> Self {
        self.knobs = knobs;
        self
    }

    #[must_use]
    pub fn knobs(&self) -> TemporalEdgeKnobs {
        self.knobs
    }
}

impl Worker for TemporalEdgeWorker {
    fn name(&self) -> &'static str {
        WorkerKind::TemporalEdge.name()
    }
    fn kind(&self) -> WorkerKind {
        WorkerKind::TemporalEdge
    }
    fn config(&self) -> WorkerConfig {
        self.config.clone()
    }
    fn skip_first_tick(&self) -> bool {
        true
    }
    fn safety_interval(&self) -> Option<std::time::Duration> {
        Some(self.config.interval.max(std::time::Duration::from_secs(60)))
    }
    fn wait_for_work(&self) -> Pin<Box<dyn Future<Output = ()> + '_>> {
        if self.config.batch_size == 0 || self.config.max_runtime.is_zero() {
            return Box::pin(std::future::pending());
        }
        Box::pin(self.queue.wait())
    }
    fn run_cycle<'a>(
        &'a self,
        ctx: &'a WorkerContext,
    ) -> Pin<Box<dyn Future<Output = Result<usize, WorkerError>> + 'a>> {
        Box::pin(do_temporal_edge_cycle(self, ctx))
    }
}

async fn do_temporal_edge_cycle(
    worker: &TemporalEdgeWorker,
    ctx: &WorkerContext,
) -> Result<usize, WorkerError> {
    let cfg = worker.config.clone();
    if cfg.batch_size == 0 {
        return Ok(0);
    }
    let knobs = worker.knobs;
    let started = Instant::now();
    let window_nanos: u64 = knobs.window_seconds.saturating_mul(1_000_000_000);

    let mut to_link: Vec<(MemoryId, MemoryId, f32)> = Vec::new();
    let mut processed = 0usize;
    // Every drained memory needs a `StageCompleted{TemporalEdge}`
    // event so wait helpers can tick the pending-stage checklist —
    // even when the predecessor lookup fails or the gap exceeds the
    // window. `per_source_edges` counts the rows the cycle will
    // commit for each source.
    let mut drained_sources: Vec<MemoryId> = Vec::new();
    let mut per_source_edges: HashMap<MemoryId, u32> = HashMap::new();
    // Real owning space for each drained source, carried through from the
    // writer's enqueue payload — the `StageCompleted{TemporalEdge}`
    // publish below stamps this instead of `SpaceId::default()` so an
    // space-scoped SUBSCRIBE filter actually matches the event.
    let mut source_spaces: HashMap<MemoryId, SpaceId> = HashMap::new();

    while processed < cfg.batch_size {
        if started.elapsed() >= cfg.max_runtime {
            break;
        }
        if ctx.is_shutdown() {
            break;
        }
        let Some(item) = worker.queue.pop() else {
            break;
        };
        let (new_memory_id, space_id, session_id, new_ts, new_vector) = item;
        processed += 1;
        drained_sources.push(new_memory_id);
        source_spaces.insert(new_memory_id, space_id);

        // Look up the predecessor via the space-timeline index in
        // its own read txn. One tiny rtxn per enqueue keeps the
        // lock contention surface minimal.
        let prev_lookup = lookup_predecessor(
            ctx,
            space_id,
            session_id,
            new_ts,
            new_memory_id,
            knobs.cross_session,
        );
        let (prev_id, prev_ts) = match prev_lookup {
            PredecessorOutcome::Found(id, ts) => (id, ts),
            PredecessorOutcome::Skip(reason) => {
                worker.metrics.inc_skip(reason);
                continue;
            }
        };

        // Gap & window check.
        let gap_nanos = new_ts.saturating_sub(prev_ts);
        if gap_nanos == 0 {
            // Equal timestamps would have failed the "strictly newer"
            // check in lookup_predecessor; the saturating_sub here is
            // defensive.
            worker.metrics.inc_skip(TemporalSkipReason::OutOfOrder);
            continue;
        }
        if gap_nanos > window_nanos {
            worker.metrics.inc_skip(TemporalSkipReason::WindowExceeded);
            continue;
        }
        let gap_seconds = (gap_nanos as f64) / 1.0e9;
        worker.metrics.observe_gap_seconds(gap_seconds);

        // Topical gate. Without this every in-window successor would
        // get a `FollowedBy` edge regardless of content — "I had
        // lunch" followed by "deployed to prod" would link. We need
        // the predecessor's vector to compute cosine; HNSW exposes no
        // per-id vector accessor, so we instead piggy-back on a knn
        // search of the new vector and read the predecessor's
        // similarity from the result set. If the predecessor doesn't
        // appear in the top-K (with K wide enough for reasonable
        // recall), it's far enough in cosine space that the gate would
        // have rejected it anyway — treat as below-topical and drop.
        //
        // All-zero stub embeddings (no model wired) produce no usable
        // topical signal; `cosine_similarity` returns `None` and we
        // skip the gate so test fixtures and pre-embedder deployments
        // still derive temporal edges.
        if !new_vector.iter().all(|c| *c == 0.0) {
            // K = 64 matches default ef_search. The widest practical
            // case is "the predecessor is a top-64 neighbour" — true
            // for any topical link in space-journaling workloads;
            // very-distant predecessors are precisely the ones we
            // want to drop.
            const TOPICAL_KNN_K: usize = 64;
            const TOPICAL_KNN_EF: usize = 128;
            let hits = ctx.ops.executor.index.search_active(
                &new_vector,
                TOPICAL_KNN_K,
                Some(TOPICAL_KNN_EF),
            );
            let prev_similarity = hits.iter().find(|(id, _)| *id == prev_id).map(|(_, s)| *s);
            // Synthesise a `None`-as-below-threshold signal: if HNSW
            // didn't return the predecessor in the top-K, the cosine
            // is below the smallest result in `hits` — necessarily
            // below the threshold for any reasonable K.
            let topical_signal = prev_similarity;
            if let Some(sim) = topical_signal {
                if sim.is_finite() && sim < knobs.topical_threshold {
                    tracing::debug!(
                        target: "brain_workers::temporal_edge",
                        source = ?new_memory_id,
                        predecessor = ?prev_id,
                        cos = sim,
                        threshold = knobs.topical_threshold,
                        "temporal-edge candidate below topical threshold; dropping"
                    );
                    worker.metrics.inc_skip(TemporalSkipReason::BelowTopical);
                    continue;
                }
            } else {
                // Predecessor not in top-K → drop. Documented above.
                tracing::debug!(
                    target: "brain_workers::temporal_edge",
                    source = ?new_memory_id,
                    predecessor = ?prev_id,
                    threshold = knobs.topical_threshold,
                    "temporal-edge predecessor not in top-K; treating as below topical threshold"
                );
                worker.metrics.inc_skip(TemporalSkipReason::BelowTopical);
                continue;
            }
        }

        // Linear decay between (1.0, weight_min) over the window.
        let normalized = 1.0 - (gap_seconds / knobs.window_seconds as f64).clamp(0.0, 1.0);
        let weight = (normalized * (1.0 - knobs.weight_min as f64) + knobs.weight_min as f64)
            .max(0.0) as f32;
        if weight < knobs.weight_min {
            // Belt-and-suspenders; shouldn't fire given the formula.
            continue;
        }

        to_link.push((prev_id, new_memory_id, weight));
        *per_source_edges.entry(new_memory_id).or_insert(0) += 1;

        if processed.is_multiple_of(16) {
            glommio::executor().yield_if_needed().await;
        }
    }

    // Write phase. One Write per cycle on the unified path: WAL
    // append, redb commit, subscribe-event burst all flow through
    // `submit(Write)`. Retries of the same cycle collapse to the
    // cached ack via the BLAKE3-hashed sorted batch.
    let created_at = now_unix_nanos();
    let written = if to_link.is_empty() {
        0
    } else {
        // One Write per owning space. `apply_link`'s tenant wall drops any
        // Memory endpoint whose row is not in `write.space_id`, so stamping
        // `SpaceId::default()` here silently discarded every FollowedBy
        // edge for real (non-default-space) tenants.
        //
        // The namespace is the other half of that same scope key, and the
        // enqueue payload does not carry it, so it is read from the source
        // memory's own row. A write that names no namespace is stamped with
        // the system one and becomes unreachable to the tenant that owns
        // the memories the edge was derived from.
        let mut by_space: HashMap<Scope, Vec<(MemoryId, MemoryId, f32)>> = HashMap::new();
        let mut scope_cache: HashMap<MemoryId, Option<Scope>> = HashMap::new();
        for link in &to_link {
            let Some(scope) = *scope_cache
                .entry(link.1)
                .or_insert_with(|| load_memory_scope(ctx, link.1))
            else {
                continue;
            };
            by_space.entry(scope).or_default().push(*link);
        }
        let real_writer = ctx
            .ops
            .executor
            .writer
            .as_any()
            .downcast_ref::<RealWriterHandle>()
            .ok_or_else(|| {
                WorkerError::Ops("temporal_edge: unified path requires RealWriterHandle".into())
            })?;
        for (scope, links) in by_space {
            let (namespace_id, space_id_bytes) = scope;
            let space = SpaceId::from(space_id_bytes);
            let namespace = NamespaceId::from(namespace_id);
            let phases: Vec<Phase> = links
                .iter()
                .map(|(from, to, weight)| Phase::Link {
                    from: NodeRef::Memory(*from),
                    to: NodeRef::Memory(*to),
                    kind: EdgeKindRef::Builtin(EdgeKind::FollowedBy),
                    weight: *weight,
                    origin: origin::AUTO_DERIVED,
                    derived_by: derived_by::TEMPORAL_WORKER,
                    disambiguator: zero_disambiguator(),
                    created_at_unix_nanos: created_at,
                })
                .collect();
            let request_hash = hash_temporal_batch(&links);
            let write = Write::from_phases(WriteId::new(), space, phases)
                .with_namespace(namespace)
                .with_request_hash(request_hash);
            real_writer
                .submit(write)
                .await
                .map_err(|e| WorkerError::Ops(format!("submit: {e:?}")))?;
        }
        to_link.len()
    };

    // Merge the real per-edge detail (predecessor memory id + real decay
    // weight, not just the count) into the successor's durable
    // write-artifact bundle, so `MEMORY_INSPECT` can show it later —
    // mirroring `extractor`'s `merge_graph_from_committed`. Keyed by successor (`new_memory_id`, the
    // second tuple element) to match `per_source_edges`'s / the
    // `StageCompleted` publish's grouping below. Best-effort: a merge
    // failure is logged and never blocks the cycle — the edges themselves
    // already committed via `submit(Write)` above.
    if written > 0 {
        let mut by_successor: HashMap<MemoryId, Vec<(MemoryId, MemoryId, f32)>> = HashMap::new();
        for (prev_id, new_memory_id, weight) in &to_link {
            by_successor.entry(*new_memory_id).or_default().push((
                *prev_id,
                *new_memory_id,
                *weight,
            ));
        }
        for (successor, links) in by_successor {
            let merged = ctx
                .ops
                .executor
                .stores
                .sweep_targets()
                .into_iter()
                .any(|store| {
                    brain_ops::memory_artifact::merge_edge_links(
                        &store,
                        successor,
                        "followed_by",
                        &links,
                    )
                    .is_ok()
                });
            if !merged {
                warn!(
                    target: "brain_workers::temporal_edge",
                    memory_id = ?successor,
                    "artifact edge merge failed (durable edges are committed; bundle detail deferred)",
                );
            }
        }
    }

    let elapsed = started.elapsed();
    worker.metrics.add_edges_written(written as u64);
    worker.metrics.observe_cycle_duration(elapsed.as_secs_f64());

    // Publish per-source `StageCompleted{TemporalEdge}` events so wait
    // helpers can tick the checklist.
    let ts = now_unix_nanos();
    for memory_id in drained_sources {
        let edges_written = per_source_edges.get(&memory_id).copied().unwrap_or(0);
        let outcome = if edges_written > 0 {
            StageOutcome::Ok
        } else {
            StageOutcome::Empty
        };
        let envelope = EventEnvelope {
            lsn: 0,
            event_type: EventType::StageCompleted,
            memory_id,
            session_id: SessionId::default(),
            kind: MemoryKind::Episodic,
            salience: 0.0,
            timestamp_unix_nanos: ts,
            text: None,
            graph_payload: None,
            edge_payload: None,
            stage_kind: Some(StageKind::TemporalEdge),
            stage_outcome: Some(outcome),
            stage_payload: Some(StagePayload::TemporalEdge(StageTemporalEdgePayload {
                edges_written,
            })),
            space_id: source_spaces.get(&memory_id).copied().unwrap_or_default(),
            vector: None,
        };
        ctx.ops.publish_stage_event(envelope).await;
    }

    trace!(
        drained = processed,
        edges_logical = written,
        cycle_ms = elapsed.as_millis() as u64,
        "temporal_edge cycle",
    );
    Ok(processed)
}

fn now_unix_nanos() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0)
}

/// Deterministic hash of a batch of `(predecessor, successor, weight)`
/// tuples. Sorted by `(predecessor, successor)` so retries hash the
/// same way regardless of drain ordering. Weight is excluded — the
/// timestamp range + window knob determine which pairs land, so the
/// pair set is the invariant the idempotency cache keys on.
fn hash_temporal_batch(pairs: &[(MemoryId, MemoryId, f32)]) -> [u8; 32] {
    let mut sorted: Vec<(MemoryId, MemoryId)> = pairs.iter().map(|(s, t, _)| (*s, *t)).collect();
    sorted.sort();
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"temporal_edge:followed_by");
    for (s, t) in &sorted {
        hasher.update(&s.to_be_bytes());
        hasher.update(&t.to_be_bytes());
    }
    *hasher.finalize().as_bytes()
}

/// Outcome of the predecessor lookup. Kept as an explicit enum so the
/// `inc_skip` reason is paired with each `Skip` variant — no separate
/// "what was the reason" inference at the call site.
enum PredecessorOutcome {
    Found(MemoryId, u64),
    Skip(TemporalSkipReason),
}

fn lookup_predecessor(
    ctx: &WorkerContext,
    space_id: SpaceId,
    session_id: SessionId,
    new_ts: u64,
    new_memory_id: MemoryId,
    cross_session: bool,
) -> PredecessorOutcome {
    for store in ctx.ops.executor.stores.sweep_targets() {
        let outcome = lookup_predecessor_in_store(
            &store,
            space_id,
            session_id,
            new_ts,
            new_memory_id,
            cross_session,
        );
        if matches!(&outcome, PredecessorOutcome::Found(_, _)) {
            return outcome;
        }
    }
    PredecessorOutcome::Skip(TemporalSkipReason::NoPrev)
}

fn lookup_predecessor_in_store(
    db: &brain_metadata::MetadataDb,
    space_id: SpaceId,
    session_id: SessionId,
    new_ts: u64,
    new_memory_id: MemoryId,
    cross_session: bool,
) -> PredecessorOutcome {
    use brain_metadata::tables::memory::flags as memory_flags;

    let rtxn = match db.read_txn() {
        Ok(t) => t,
        Err(_) => return PredecessorOutcome::Skip(TemporalSkipReason::NoPrev),
    };
    let timeline_t = match rtxn.open_table(MEMORIES_BY_SPACE_TIMELINE_TABLE) {
        Ok(t) => t,
        Err(_) => return PredecessorOutcome::Skip(TemporalSkipReason::NoPrev),
    };

    // The new memory's owning namespace is the outer half of the
    // timeline scope key; read it from the memory's own row so the scan
    // stays inside this tenant's keyspace. A missing row (shouldn't
    // happen — we're processing its enqueue) falls back to the system
    // namespace.
    let namespace_id = {
        let memories_t = match rtxn.open_table(MEMORIES_TABLE) {
            Ok(t) => t,
            Err(_) => return PredecessorOutcome::Skip(TemporalSkipReason::NoPrev),
        };
        let row = memories_t.get(&new_memory_id.to_be_bytes());
        match row {
            Ok(Some(g)) => g.value().namespace_id,
            _ => brain_core::NamespaceId::SYSTEM.raw(),
        }
    };

    // Exclude all rows at the new memory's timestamp by ending the scan
    // at the exclusive time prefix for this namespace and space.
    let lower = space_timeline_prefix_space(namespace_id, space_id.0.into_bytes());
    let upper_24 = space_timeline_prefix_space_time(namespace_id, space_id.0.into_bytes(), new_ts);

    let lower_slice = lower.as_slice();
    let upper_slice = upper_24.as_slice();
    let iter = match timeline_t.range(lower_slice..upper_slice) {
        Ok(it) => it,
        Err(_) => return PredecessorOutcome::Skip(TemporalSkipReason::NoPrev),
    };

    // Walk to the last row by consuming the iterator. Most spaces
    // produce ≤1 memory per cycle; the iterator length is bounded by
    // how many rows the space has within the window-equivalent slice.
    // For tighter performance once it's a hot path we can add a
    // reverse-iter API to redb; for now, forward + last() is fine.
    let mut last_key: Option<Vec<u8>> = None;
    for entry in iter {
        let Ok((k, _v)) = entry else { continue };
        last_key = Some(k.value().to_vec());
    }
    drop(timeline_t);
    let Some(last_key_bytes) = last_key else {
        return PredecessorOutcome::Skip(TemporalSkipReason::NoPrev);
    };
    let Ok(last_key) = <&[u8; SPACE_TIMELINE_KEY_LEN]>::try_from(last_key_bytes.as_slice()) else {
        return PredecessorOutcome::Skip(TemporalSkipReason::NoPrev);
    };

    let prev_ts = space_timeline_created_at(last_key);
    let prev_session = space_timeline_session_id(last_key);
    let prev_mem_bytes = space_timeline_memory_id(last_key);
    let prev_id = MemoryId::from_be_bytes(prev_mem_bytes);

    // Order check — the range scan is upper-exclusive on the
    // (space, ts)-prefix, so prev_ts < new_ts MUST hold. Defensive.
    if prev_ts >= new_ts {
        return PredecessorOutcome::Skip(TemporalSkipReason::OutOfOrder);
    }
    if prev_id == new_memory_id {
        // The new memory hasn't been committed for an external
        // observer yet, so it can't be its own predecessor — but
        // belt-and-suspenders.
        return PredecessorOutcome::Skip(TemporalSkipReason::OutOfOrder);
    }
    if !cross_session && prev_session != session_id.0 {
        return PredecessorOutcome::Skip(TemporalSkipReason::CrossContext);
    }

    // Tombstone check via the main metadata table.
    let memories_t = match rtxn.open_table(MEMORIES_TABLE) {
        Ok(t) => t,
        Err(_) => return PredecessorOutcome::Skip(TemporalSkipReason::NoPrev),
    };
    let row = match memories_t.get(prev_mem_bytes) {
        Ok(Some(g)) => g.value(),
        _ => return PredecessorOutcome::Skip(TemporalSkipReason::NoPrev),
    };
    if row.flags & (memory_flags::HARD_FORGOTTEN | (1 << 4/* tombstoned, see flags */)) != 0
        || row.tombstoned_at_unix_nanos.is_some()
    {
        return PredecessorOutcome::Skip(TemporalSkipReason::Tombstoned);
    }

    // Suppress unused-import warnings when this module's tests strip
    // some helpers.
    let _ = (EdgeKey::from_kind_prefix, NodeRef::Memory(prev_id));

    PredecessorOutcome::Found(prev_id, prev_ts)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memories_temporal_predecessor_same_nanos() {
        use brain_metadata::tables::memory::{space_timeline_key, MemoryMetadata};
        use brain_metadata::MetadataDb;

        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("metadata.redb")).unwrap();
        let namespace = NamespaceId::SYSTEM;
        let space = SpaceId::new();
        let session = SessionId(9);
        let created_at = 17_000_000_001;
        let probe_at = created_at + 2;

        let wtxn = db.write_txn().unwrap();
        {
            let mut memories = wtxn.open_table(MEMORIES_TABLE).unwrap();
            let mut timeline = wtxn.open_table(MEMORIES_BY_SPACE_TIMELINE_TABLE).unwrap();
            for slot in [2u64, 1] {
                let id = MemoryId::from_raw(u128::from(slot));
                let row = MemoryMetadata::new_active(
                    id,
                    namespace,
                    space,
                    session,
                    slot,
                    1,
                    None,
                    brain_core::TrustTier::Observed,
                    MemoryKind::Episodic,
                    [0; 16],
                    1.0,
                    16,
                    created_at,
                );
                memories.insert(id.to_be_bytes(), row).unwrap();
                let key = space_timeline_key(
                    namespace.raw(),
                    space.0.into_bytes(),
                    created_at,
                    session.0,
                    id.to_be_bytes(),
                );
                timeline.insert(key.as_slice(), ()).unwrap();
            }
        }
        wtxn.commit().unwrap();

        let probe = || {
            lookup_predecessor_in_store(&db, space, session, probe_at, MemoryId::from_raw(3), false)
        };
        let PredecessorOutcome::Found(id, timestamp) = probe() else {
            panic!("expected a predecessor from the two tied memories");
        };
        assert_eq!(id, MemoryId::from_raw(2));
        assert_eq!(timestamp, created_at);

        let wtxn = db.write_txn().unwrap();
        {
            let mut timeline = wtxn.open_table(MEMORIES_BY_SPACE_TIMELINE_TABLE).unwrap();
            let malformed = space_timeline_prefix_space_time(
                namespace.raw(),
                space.0.into_bytes(),
                probe_at - 1,
            );
            timeline.insert(malformed.as_slice(), ()).unwrap();
        }
        wtxn.commit().unwrap();
        assert!(matches!(
            probe(),
            PredecessorOutcome::Skip(TemporalSkipReason::NoPrev)
        ));
    }

    #[test]
    fn default_knobs_match_constants() {
        let k = TemporalEdgeKnobs::default();
        assert!(
            (k.topical_threshold - DEFAULT_TEMPORAL_EDGE_TOPICAL_THRESHOLD).abs() < f32::EPSILON
        );
        assert_eq!(k.window_seconds, DEFAULT_WINDOW_SECONDS);
        assert!((k.weight_min - DEFAULT_WEIGHT_MIN).abs() < f32::EPSILON);
        assert_eq!(k.cross_session, DEFAULT_CROSS_SESSION);
    }

    #[test]
    fn cosine_similarity_orthogonal_returns_zero() {
        let a = [1.0, 0.0, 0.0, 0.0];
        let b = [0.0, 1.0, 0.0, 0.0];
        let cos = cosine_similarity(&a, &b).expect("finite cosine for non-zero vectors");
        assert!(cos.abs() < 1e-6, "orthogonal cosine ≈ 0, got {cos}");
    }

    #[test]
    fn cosine_similarity_identical_returns_one() {
        let a = [1.0_f32, 2.0, 3.0];
        let cos = cosine_similarity(&a, &a).expect("finite cosine for non-zero vectors");
        assert!((cos - 1.0).abs() < 1e-6, "identical cosine ≈ 1, got {cos}");
    }

    #[test]
    fn cosine_similarity_zero_vector_returns_none() {
        let a = [0.0_f32, 0.0, 0.0];
        let b = [1.0_f32, 2.0, 3.0];
        assert!(cosine_similarity(&a, &b).is_none());
        assert!(cosine_similarity(&a, &a).is_none());
    }
}
