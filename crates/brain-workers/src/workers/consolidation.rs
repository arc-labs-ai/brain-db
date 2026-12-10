//! Consolidation worker.
//!
//! Identifies clusters of recent Episodic memories in the same
//! context, asks the [`Summarizer`] for a summary, and encodes the
//! result as a Consolidated memory with DERIVED_FROM edges back to
//! the sources. Source rows get their `consolidated_at_unix_nanos`
//! stamped so future cycles skip them.
//!
//! Consolidation is purely additive. A source is stamped and left in
//! place: the worker never reads a source's salience, never tombstones
//! or deletes one, and has no eviction, expiry or pruning threshold of
//! any kind. Consolidating a cluster adds one memory and removes none.
//!
//! Without an LLM-backed [`Summarizer`] injected, every cycle is a
//! no-op and no Consolidated memory is ever produced.
//!
//! ## Idempotency
//!
//! The encode, its edges and the source stamps are not one transaction:
//! the stamp is a follow-up write txn. Restart-safety rests instead on a
//! **deterministic `RequestId`** derived from the sorted set of source
//! ids. A partial-crash retry replays the same encode — the writer's
//! idempotency cache returns the same memory id — and re-stamps the
//! sources, which is set-once and a no-op when already set. A cluster
//! therefore never yields a duplicate Consolidated memory.
//!
//! ## Clustering
//!
//! Consolidation always clusters recent Episodic memories in the same
//! context by vector cosine similarity. Each candidate's write-time
//! vector is resolved through its metadata pointer and opened from its space's
//! sealed frame. A candidate whose vector cannot be reached is skipped. Surviving
//! candidates are grouped by [`cluster_by_similarity`] within the same
//! subject, using mutual nearest neighbours above the cosine threshold.
//! Groups below `min_cluster_size` are dropped; each returned cluster is
//! consolidated independently.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use brain_core::{
    EdgeKind, EdgeKindRef, MemoryId, MemoryKind, NamespaceId, NodeRef, RequestId, Salience,
    SessionId, SpaceId,
};
use brain_embed::VECTOR_DIM;
use brain_metadata::tables::memory::MEMORIES_TABLE;
use brain_ops::write::{Phase, Write, WriteId};
use brain_ops::writer::RealWriterHandle;
use redb::ReadableTable;
use tracing::trace;
use uuid::Uuid;

use crate::config::{WorkerConfig, WorkerKind};
use crate::context::WorkerContext;
use crate::error::WorkerError;
use crate::summarizer::{Summarizer, SummarizerError};
use crate::worker::Worker;

/// Minimum cosine for a duplicate link. No measured bucket collapses at
/// this threshold: the largest component is four rows (19% of its bucket),
/// and 9.1% of rows qualify for consolidation. Below 0.82 chaining returns;
/// at 0.92 consolidation is inert on real 1024-dimension vectors.
pub const DEFAULT_CONSOLIDATION_SIMILARITY_THRESHOLD: f32 = 0.86;

/// Refuse only singletons: duplicate pairs are the commonest redundancy
/// shape, comprising 72% of measured components. One LLM summary per pair
/// keeps the measured cost small: 18 summaries per 419-memory space.
pub const DEFAULT_MIN_CLUSTER_SIZE: usize = 2;

/// Bounds bridging through each memory to its mutual nearest neighbours.
/// Three admits the pairs and triples that dominate measured component
/// sizes at a usable threshold.
const CLUSTER_MUTUAL_K: usize = 3;

/// default — only memories created within this window are
/// candidates ("temporally close" — 24 h).
pub const DEFAULT_RECENCY_WINDOW: Duration = Duration::from_secs(24 * 3600);

/// The salience a Consolidated memory is encoded with.
/// 90-day half-life gives them durable presence.
pub const DEFAULT_INITIAL_SALIENCE: f32 = 0.7;

// ---------------------------------------------------------------------------
// Cluster candidate + clustering algorithm.
// ---------------------------------------------------------------------------

/// Pure-helper input carrying the memory's subject and stored vector.
#[derive(Clone, Debug)]
pub struct ClusterCandidate {
    pub memory_id: MemoryId,
    pub vector: [f32; VECTOR_DIM],
    pub created_at_unix_nanos: u64,
    /// The memory's subject, when it has one. `None` means the memory names no
    /// subject — a subjectless memory is never merged with a subject-named one,
    /// because that would attribute an unattributed claim to a person.
    pub subject: Option<[u8; 16]>,
}

/// A row of the window scan: identity, subject and creation time. Vectors are
/// resolved per candidate in a second pass, into [`ClusterCandidate`].
#[derive(Clone, Debug)]
struct WindowCandidate {
    memory_id: MemoryId,
    created_at_unix_nanos: u64,
    subject: Option<[u8; 16]>,
}

/// The full tenant + conversation bucket a candidate belongs to.
///
/// Clustering MUST never cross this boundary: a `SessionId` is only
/// unique within a `(namespace, space)` — two different spaces can both
/// carry `SessionId(1)`, and `SessionId(0)` is the shared default every
/// session-less encode uses. Bucketing by session alone would cluster
/// and summarize memories from different tenants into one row; keying on
/// the whole tuple keeps each tenant/space/session isolated.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct BucketKey {
    namespace_id: u32,
    space_id_bytes: [u8; 16],
    session: SessionId,
}

impl BucketKey {
    fn namespace(&self) -> NamespaceId {
        NamespaceId::from(self.namespace_id)
    }
    fn space(&self) -> SpaceId {
        SpaceId::from(self.space_id_bytes)
    }
}

/// Compute cosine similarity. Returns 0.0 if either vector is the
/// zero vector (defensive — undefined cosine).
#[must_use]
pub fn cosine(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (x, y) in a.iter().zip(b.iter()) {
        let xf = f64::from(*x);
        let yf = f64::from(*y);
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    if na == 0.0 || nb == 0.0 {
        return 0.0;
    }
    (dot / (na.sqrt() * nb.sqrt())) as f32
}

/// The longest [`cluster_by_similarity`] runs before handing the thread back.
///
/// Glommio's own preemption (`yield_if_needed`) fires on the executor's
/// preempt timer, which is 100 ms unless a queue asks for less — so it bounds
/// a foreground stall at the timer, not at the work. A fixed slice bounds it
/// at the slice.
const CLUSTER_SLICE: Duration = Duration::from_millis(2);

/// Time spent on the current slice of a long synchronous computation.
struct Slice(Instant);

impl Slice {
    fn start() -> Self {
        Self(Instant::now())
    }

    /// Yield this task's queue if the slice is spent, then start a new one.
    async fn tick(&mut self) {
        if self.0.elapsed() >= CLUSTER_SLICE {
            glommio::executor().yield_task_queue_now().await;
            self.0 = Instant::now();
        }
    }
}

/// Cluster memories linked by mutual top-k cosine neighbours within one
/// subject, with every link clearing the similarity threshold. A cluster
/// can never contain two subjects or mix named and subjectless memories.
/// Clusters smaller than `min_cluster_size` are dropped. Order within / across
/// returned clusters is unspecified.
///
/// Hands the thread back to the shard's other task queues every 2 ms of
/// work, so a bucket of any size delays a foreground request by at most
/// that long. Must run on a glommio executor.
#[allow(clippy::needless_range_loop)] // i + j indexing is clearer here than enumerate
#[must_use]
pub async fn cluster_by_similarity(
    candidates: &[ClusterCandidate],
    similarity_threshold: f32,
    min_cluster_size: usize,
) -> Vec<Vec<MemoryId>> {
    let n = candidates.len();
    if n < min_cluster_size {
        return Vec::new();
    }

    // Union-find over candidate indices.
    let mut parent: Vec<usize> = (0..n).collect();
    fn find(parent: &mut [usize], i: usize) -> usize {
        if parent[i] == i {
            return i;
        }
        let root = find(parent, parent[i]);
        parent[i] = root;
        root
    }
    fn union(parent: &mut [usize], i: usize, j: usize) {
        let ri = find(parent, i);
        let rj = find(parent, j);
        if ri != rj {
            parent[ri] = rj;
        }
    }

    let mut slice = Slice::start();
    let mut neighbours: Vec<Vec<(usize, f32)>> = vec![Vec::new(); n];
    for i in 0..n {
        slice.tick().await;
        for j in (i + 1)..n {
            // Subject identity is a hard boundary, including named versus
            // subjectless claims; similarity can never override attribution.
            if candidates[i].subject != candidates[j].subject {
                continue;
            }
            let similarity = cosine(&candidates[i].vector, &candidates[j].vector);
            if similarity >= similarity_threshold {
                neighbours[i].push((j, similarity));
                neighbours[j].push((i, similarity));
            }
        }
    }
    for nearest in &mut neighbours {
        slice.tick().await;
        nearest.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        // Keep every neighbour tied with the k-th, not the first k by index.
        // Truncating a tie is arbitrary: in a group of exact duplicates every
        // member would list the lowest k indices, the rest would be listed by
        // nobody, and the group would cap at k + 1 with its tail orphaned.
        // Ties only arise between duplicates, so this bounds no less bridging.
        if let Some(&(_, kth)) = nearest.get(CLUSTER_MUTUAL_K - 1) {
            nearest.retain(|&(_, similarity)| similarity >= kth);
        }
    }
    for i in 0..n {
        slice.tick().await;
        for &(j, _) in &neighbours[i] {
            if i < j && neighbours[j].iter().any(|&(other, _)| other == i) {
                union(&mut parent, i, j);
            }
        }
    }

    // Group indices by root.
    let mut groups: BTreeMap<usize, Vec<MemoryId>> = BTreeMap::new();
    for i in 0..n {
        let root = find(&mut parent, i);
        groups
            .entry(root)
            .or_default()
            .push(candidates[i].memory_id);
    }

    groups
        .into_values()
        .filter(|g| g.len() >= min_cluster_size)
        .collect()
}

// ---------------------------------------------------------------------------
// Deterministic request_id (idempotency).
// ---------------------------------------------------------------------------

/// Hash the sorted source ids to a stable 16-byte `RequestId`. The
/// same `RequestId` must return the same `MemoryId`; this lets a
/// partial-crash retry land on the same Consolidated memory without
/// duplication.
#[must_use]
pub fn deterministic_request_id(source_ids: &[MemoryId]) -> RequestId {
    let mut sorted: Vec<MemoryId> = source_ids.to_vec();
    sorted.sort();
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"brain/consolidation/v1");
    for id in &sorted {
        hasher.update(&id.to_be_bytes());
    }
    let digest = hasher.finalize();
    let mut bytes = [0u8; 16];
    bytes.copy_from_slice(&digest.as_bytes()[..16]);
    RequestId(Uuid::from_bytes(bytes))
}

// ---------------------------------------------------------------------------
// ConsolidationWorker.
// ---------------------------------------------------------------------------

pub struct ConsolidationWorker {
    config: WorkerConfig,
    summarizer: Arc<dyn Summarizer>,
    similarity_threshold: f32,
    min_cluster_size: usize,
    recency_window: Duration,
    initial_salience: f32,
}

impl ConsolidationWorker {
    #[must_use]
    pub fn new(summarizer: Arc<dyn Summarizer>) -> Self {
        Self {
            config: WorkerConfig::defaults_for(WorkerKind::Consolidation),
            summarizer,
            similarity_threshold: DEFAULT_CONSOLIDATION_SIMILARITY_THRESHOLD,
            min_cluster_size: DEFAULT_MIN_CLUSTER_SIZE,
            recency_window: DEFAULT_RECENCY_WINDOW,
            initial_salience: DEFAULT_INITIAL_SALIENCE,
        }
    }

    #[must_use]
    pub fn with_config(mut self, cfg: WorkerConfig) -> Self {
        self.config = cfg;
        self
    }
    #[must_use]
    pub fn with_similarity_threshold(mut self, t: f32) -> Self {
        self.similarity_threshold = t;
        self
    }
    #[must_use]
    pub fn with_min_cluster_size(mut self, n: usize) -> Self {
        self.min_cluster_size = n;
        self
    }
    #[must_use]
    pub fn with_recency_window(mut self, d: Duration) -> Self {
        self.recency_window = d;
        self
    }
    #[must_use]
    pub fn with_initial_salience(mut self, s: f32) -> Self {
        self.initial_salience = s;
        self
    }
}

impl Worker for ConsolidationWorker {
    fn name(&self) -> &'static str {
        WorkerKind::Consolidation.name()
    }
    fn kind(&self) -> WorkerKind {
        WorkerKind::Consolidation
    }
    fn config(&self) -> WorkerConfig {
        self.config.clone()
    }
    fn run_cycle<'a>(
        &'a self,
        ctx: &'a WorkerContext,
    ) -> Pin<Box<dyn Future<Output = Result<usize, WorkerError>> + 'a>> {
        Box::pin(do_consolidation_cycle(self, ctx))
    }
}

// ---------------------------------------------------------------------------
// Cycle body.
// ---------------------------------------------------------------------------

async fn do_consolidation_cycle(
    worker: &ConsolidationWorker,
    ctx: &WorkerContext,
) -> Result<usize, WorkerError> {
    let cfg = worker.config.clone();
    if cfg.batch_size == 0 {
        return Ok(0);
    }

    // A deployment with no summarization backend does no clustering work
    // at all, rather than discovering it one summarize call in.
    if !worker.summarizer.enabled() {
        return Ok(0);
    }

    let now_nanos = now_unix_nanos();
    let recency_floor_nanos = now_nanos
        .saturating_sub(u64::try_from(worker.recency_window.as_nanos()).unwrap_or(u64::MAX));

    // 1. Collect candidate Episodics grouped by context. Single read
    //    txn; no .await inside the lock.
    let by_context = collect_candidates_by_context(ctx, recency_floor_nanos)?;
    let started = Instant::now();
    let mut consolidations = 0usize;

    for (bucket, candidates) in by_context {
        let session_id = bucket.session;
        // A consolidation is paid for by the tenant whose memories it
        // consolidates. Resolved once per bucket because a bucket is one
        // `(namespace, space, session)` by construction.
        let bucket_namespace = namespace_name_for(ctx, bucket.namespace());
        if started.elapsed() >= cfg.max_runtime {
            break;
        }
        if consolidations >= cfg.batch_size {
            break;
        }
        if ctx.is_shutdown() {
            break;
        }

        // Group this bucket by subject and mutual cosine neighbours.
        // Resolve each candidate's pointer and open its frame. A candidate
        // without a reachable vector is left out of clustering.
        let clusters: Vec<Vec<MemoryId>> = {
            let mut resolved: Vec<ClusterCandidate> = Vec::with_capacity(candidates.len());
            for cand in &candidates {
                let Some(vector) = frame_vector(ctx, cand.memory_id)? else {
                    continue; // fail-soft: no stored vector for this id
                };
                resolved.push(ClusterCandidate {
                    memory_id: cand.memory_id,
                    vector,
                    created_at_unix_nanos: cand.created_at_unix_nanos,
                    subject: cand.subject,
                });
            }
            cluster_by_similarity(
                &resolved,
                worker.similarity_threshold,
                worker.min_cluster_size,
            )
            .await
        };

        for cluster in clusters {
            if consolidations >= cfg.batch_size {
                break;
            }
            // Skip if any source is already consolidated.
            if any_already_consolidated(ctx, &cluster)? {
                continue;
            }
            // Fetch source texts. Empty/missing rows → skip cluster.
            let Some(texts) = fetch_texts(ctx, &cluster)? else {
                continue;
            };
            // Summarize.
            let summary_texts: Vec<&str> = texts.iter().map(String::as_str).collect();
            let summary = match worker
                .summarizer
                .summarize(&bucket_namespace, &summary_texts)
                .await
            {
                Ok(s) => s,
                Err(SummarizerError::Disabled) => return Ok(consolidations),
                Err(SummarizerError::Failed(e)) => {
                    trace!(error = %e, "summarizer failed; skipping cluster");
                    continue;
                }
            };
            if summary.is_empty() {
                continue;
            }
            // Embed. The summary is billed to the same namespace that paid
            // for the memories it consolidates; a namespace that registered
            // no embedding credential embeds on the operator's key.
            let embedder = match brain_ops::handlers::embed_credential::embedder_for(
                &ctx.ops,
                &bucket_namespace,
                bucket.space().into(),
                brain_ops::handlers::embed_credential::EmbedUse::Read,
            )
            .await
            {
                Ok(embedder) => embedder,
                // Unstamped sources are eligible again on the next cycle.
                Err(brain_ops::OpError::Overloaded(_)) => break,
                Err(error) => return Err(WorkerError::Ops(format!("embed: {error}"))),
            };
            let vector = brain_ops::embedding::embed_reactor_safe(&embedder, &summary)
                .await
                .map_err(|e| WorkerError::Ops(format!("embed: {e:?}")))?;
            // Reserve a fresh MemoryId, then build a multi-phase Write
            // through the unified path. Deterministic request_id
            // → WriteId so a restart-retry hits the writer's
            // idempotency cache instead of minting a duplicate row.
            let request_id = deterministic_request_id(&cluster);
            // The consolidated memory belongs to the SOURCE cluster's
            // tenant + space — never NIL/SYSTEM. Folding the source space
            // into both the WriteId and the Write keeps the summary inside
            // the same isolation boundary its sources live in.
            let source_space = bucket.space();
            let source_namespace = bucket.namespace();
            let memory_id = ctx
                .ops
                .executor
                .writer
                .reserve_memory_id(source_namespace)
                .await
                .map_err(|e| WorkerError::Ops(format!("reserve_memory_id: {e:?}")))?;
            let created_at = now_nanos;
            // §12a: a consolidation is a derived row, so its tier is the
            // `MIN` over the tier of every memory in its cluster. One
            // REPORTED source pulls the summary to REPORTED — an abstraction
            // cannot launder its inputs upward, which is the same rule an
            // extraction obeys over its evidence. A cluster whose tiers
            // cannot all be read produces no summary rather than one at a
            // tier nobody wrote.
            let derived_tier = {
                let store = ctx
                    .ops
                    .executor
                    .stores
                    .get(source_namespace)
                    .map_err(|e| WorkerError::Ops(format!("consolidation store: {e:?}")))?;
                let rtxn = store
                    .read_txn()
                    .map_err(|e| WorkerError::Ops(format!("consolidation read_txn: {e:?}")))?;
                match brain_metadata::tables::memory::derived_tier_over_evidence_ro(&rtxn, &cluster)
                {
                    Ok(t) => t,
                    Err(e) => {
                        tracing::warn!(
                            error = %e,
                            "consolidation skipped: the MIN over its cluster's tiers is not \
                             computable, and a substituted tier would raise the summary",
                        );
                        continue;
                    }
                }
            };
            // A summary over several subjects' memories has no single
            // contributing subject, and §3c's shared-row mechanism — a
            // stored-random row key wrapped once per listed subject — is not
            // built, so it names none and its typed-graph half is refused.
            let mut phases: Vec<Phase> = Vec::with_capacity(1 + cluster.len());
            phases.push(Phase::UpsertMemory {
                id: memory_id,
                text: summary,
                vector: Box::new(vector),
                kind: MemoryKind::Consolidated,
                salience: Salience::new(worker.initial_salience),
                session_id,
                subject: None,
                tier: derived_tier,
                created_at_unix_nanos: created_at,
                // Consolidated memories synthesise content from their
                // sources; they carry no single client event time.
                occurred_at_unix_nanos: None,
                arena_slot: memory_id.slot(),
                embedding_model_fp: ctx.ops.executor.embedder.fingerprint(),
                content_hash: None,
                deduplicate: false,
            });
            for source_id in &cluster {
                phases.push(Phase::Link {
                    from: NodeRef::Memory(memory_id),
                    to: NodeRef::Memory(*source_id),
                    kind: EdgeKindRef::Builtin(EdgeKind::DerivedFrom),
                    weight: 1.0,
                    origin: brain_metadata::tables::edge::origin::EXPLICIT,
                    derived_by: brain_metadata::tables::edge::derived_by::CONSOLIDATION_WORKER,
                    disambiguator: brain_metadata::tables::edge::zero_disambiguator(),
                    created_at_unix_nanos: created_at,
                });
            }
            let real_writer = ctx
                .ops
                .executor
                .writer
                .as_any()
                .downcast_ref::<RealWriterHandle>()
                .ok_or_else(|| {
                    WorkerError::Ops("consolidation: unified path requires RealWriterHandle".into())
                })?;
            let write = Write::from_phases(
                WriteId::from_request(request_id, source_space),
                source_space,
                phases,
            )
            .with_namespace(source_namespace);
            let _ack = real_writer
                .submit(write)
                .await
                .map_err(|e| WorkerError::Ops(format!("submit: {e:?}")))?;
            // Stamp sources. Idempotent: set-once on consolidated_at.
            stamp_sources(ctx, &cluster, now_nanos)?;
            consolidations += 1;
        }
    }

    trace!(
        consolidations,
        cycle_ms = started.elapsed().as_millis() as u64,
        "consolidation cycle"
    );
    Ok(consolidations)
}

// ---------------------------------------------------------------------------
// Helpers: read metadata, fetch texts, stamp.
// ---------------------------------------------------------------------------

fn collect_candidates_by_context(
    ctx: &WorkerContext,
    recency_floor_nanos: u64,
) -> Result<BTreeMap<BucketKey, Vec<WindowCandidate>>, WorkerError> {
    let mut by_context: BTreeMap<BucketKey, Vec<WindowCandidate>> = BTreeMap::new();
    for store in ctx.ops.executor.stores.sweep_targets() {
        let rtxn = store
            .read_txn()
            .map_err(|e| WorkerError::Ops(format!("consolidation read_txn: {e:?}")))?;
        let table = rtxn
            .open_table(MEMORIES_TABLE)
            .map_err(|e| WorkerError::Ops(format!("open MEMORIES: {e:?}")))?;
        for entry in table
            .iter()
            .map_err(|e| WorkerError::Ops(format!("iter MEMORIES: {e:?}")))?
        {
            let (_, value) = entry.map_err(|e| WorkerError::Ops(format!("row: {e:?}")))?;
            let meta = value.value();
            if meta.created_at_unix_nanos < recency_floor_nanos
                || meta.tombstoned_at_unix_nanos.is_some()
                || meta.consolidated_at_unix_nanos.is_some()
            {
                continue;
            }
            let Ok(kind) = meta.kind() else { continue };
            if kind != MemoryKind::Episodic {
                continue;
            }
            by_context
                .entry(BucketKey {
                    namespace_id: meta.namespace_id,
                    space_id_bytes: meta.space_id_bytes,
                    session: meta.session(),
                })
                .or_default()
                .push(WindowCandidate {
                    memory_id: meta.memory_id(),
                    created_at_unix_nanos: meta.created_at_unix_nanos,
                    subject: meta.subject().map(|subject| subject.to_bytes()),
                });
        }
    }
    Ok(by_context)
}

fn frame_vector(
    ctx: &WorkerContext,
    id: MemoryId,
) -> Result<Option<[f32; VECTOR_DIM]>, WorkerError> {
    for store in ctx.ops.executor.stores.sweep_targets() {
        let rtxn = store
            .read_txn()
            .map_err(|e| WorkerError::Ops(format!("consolidation vector read_txn: {e:?}")))?;
        // A vector that will not open is an erased subject's embedding, so
        // this memory drops out of the clustering pass — which is the
        // guarantee working. Logged rather than swallowed, and kept distinct
        // from "this store does not hold the row", which is the `Ok(None)`
        // the loop continues on.
        match brain_metadata::memory_frames::read_memory_frame(&store, &rtxn, id) {
            Ok(Some(vector)) => return Ok(Some(vector)),
            Ok(None) => {}
            Err(e) => {
                tracing::warn!(
                    target: "brain_workers::consolidation",
                    ?id,
                    error = %e,
                    "stored vector did not open; this memory is left out of consolidation",
                );
                return Ok(None);
            }
        }
    }
    Ok(None)
}

fn any_already_consolidated(
    ctx: &WorkerContext,
    cluster: &[MemoryId],
) -> Result<bool, WorkerError> {
    for store in ctx.ops.executor.stores.sweep_targets() {
        let rtxn = store
            .read_txn()
            .map_err(|e| WorkerError::Ops(format!("any-consol read_txn: {e:?}")))?;
        let table = rtxn
            .open_table(MEMORIES_TABLE)
            .map_err(|e| WorkerError::Ops(format!("open MEMORIES: {e:?}")))?;
        for id in cluster {
            if let Some(access) = table
                .get(id.to_be_bytes())
                .map_err(|e| WorkerError::Ops(format!("get: {e:?}")))?
            {
                if access.value().consolidated_at_unix_nanos.is_some() {
                    return Ok(true);
                }
            }
        }
    }
    Ok(false)
}

/// Read placeholder texts for the cluster's source memories.
///
/// `MemoryMetadata` carries only `text_size`, not the text, and this
/// function does not read `TEXTS_TABLE` — where a memory's text
/// actually lives. It synthesizes a stable `"memory_<id>"` string per
/// source instead, so what the summarizer receives is deterministic but
/// synthetic. A [`Summarizer`] implementation that wants the real text
/// must fetch it itself, by memory id, from the metadata store.
fn fetch_texts(
    ctx: &WorkerContext,
    cluster: &[MemoryId],
) -> Result<Option<Vec<String>>, WorkerError> {
    let mut texts = Vec::with_capacity(cluster.len());
    let mut seen: HashSet<MemoryId> = HashSet::with_capacity(cluster.len());
    for id in cluster {
        if !seen.insert(*id) {
            continue;
        }
        let mut found = false;
        for store in ctx.ops.executor.stores.sweep_targets() {
            let rtxn = store
                .read_txn()
                .map_err(|e| WorkerError::Ops(format!("fetch_texts read_txn: {e:?}")))?;
            let table = rtxn
                .open_table(MEMORIES_TABLE)
                .map_err(|e| WorkerError::Ops(format!("open MEMORIES: {e:?}")))?;
            if table
                .get(id.to_be_bytes())
                .map_err(|e| WorkerError::Ops(format!("get: {e:?}")))?
                .is_some()
            {
                found = true;
                break;
            }
        }
        if !found {
            return Ok(None);
        }
        // v1: no arena yet → use a synthetic placeholder. The text
        // is stable per memory_id so the request_id derived from the
        // cluster + summary is deterministic across retries.
        texts.push(format!("memory_{}", id.raw()));
    }
    Ok(Some(texts))
}

fn stamp_sources(
    ctx: &WorkerContext,
    cluster: &[MemoryId],
    now_unix_nanos: u64,
) -> Result<(), WorkerError> {
    for metadata in ctx.ops.executor.stores.sweep_targets() {
        let wtxn = metadata
            .write_txn()
            .map_err(|e| WorkerError::Ops(format!("stamp write_txn: {e:?}")))?;
        {
            let mut table = wtxn
                .open_table(MEMORIES_TABLE)
                .map_err(|e| WorkerError::Ops(format!("stamp open MEMORIES: {e:?}")))?;
            let unique: BTreeSet<MemoryId> = cluster.iter().copied().collect();
            for id in unique {
                let key = id.to_be_bytes();
                let prior = table
                    .get(key)
                    .map_err(|e| WorkerError::Ops(format!("stamp get: {e:?}")))?
                    .map(|a| a.value());
                let Some(mut meta) = prior else { continue };
                if meta.consolidated_at_unix_nanos.is_some() {
                    continue; // set-once idempotency
                }
                meta.consolidated_at_unix_nanos = Some(now_unix_nanos);
                table
                    .insert(key, meta)
                    .map_err(|e| WorkerError::Ops(format!("stamp insert: {e:?}")))?;
            }
        }
        wtxn.commit()
            .map_err(|e| WorkerError::Ops(format!("stamp commit: {e:?}")))?;
    }
    Ok(())
}

/// The namespace name a consolidation bills to.
///
/// Falls back to the system namespace so an unresolvable id degrades to "no
/// credential for this namespace" rather than panicking a worker cycle.
fn namespace_name_for(ctx: &WorkerContext, namespace: NamespaceId) -> String {
    ctx.ops
        .executor
        .stores
        .shared()
        .read_txn()
        .ok()
        .and_then(|rtxn| {
            brain_metadata::namespace::namespace_name(&rtxn, namespace)
                .ok()
                .flatten()
        })
        .unwrap_or_else(|| brain_extractors::SYSTEM_NAMESPACE.to_string())
}

fn now_unix_nanos() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| u64::try_from(d.as_nanos()).unwrap_or(u64::MAX))
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use brain_embed::{Dispatcher, EmbedBatchFuture, EmbedFuture};
    use brain_metadata::llm_credential::LlmCredentialError;
    use brain_metadata::tables::memory::MemoryMetadata;
    use brain_ops::embed_credential::{TenantEmbedderResolutionError, TenantEmbedderResolver};
    use std::rc::Rc;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    #[derive(Debug, Default)]
    struct CountingEmbedder(AtomicUsize);

    impl Dispatcher for CountingEmbedder {
        fn embed<'a>(&'a self, _: &'a str) -> EmbedFuture<'a> {
            Box::pin(async move {
                self.0.fetch_add(1, Ordering::Relaxed);
                Ok([1.0; VECTOR_DIM])
            })
        }

        fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> EmbedBatchFuture<'a> {
            Box::pin(async move {
                self.0.fetch_add(texts.len(), Ordering::Relaxed);
                Ok(vec![[1.0; VECTOR_DIM]; texts.len()])
            })
        }

        fn query_prefix(&self) -> &str {
            ""
        }

        fn fingerprint(&self) -> [u8; 16] {
            [0xCD; 16]
        }
    }

    #[derive(Debug)]
    struct Resolver {
        busy: AtomicBool,
        space: SpaceId,
        tenant: Arc<CountingEmbedder>,
    }

    impl TenantEmbedderResolver for Resolver {
        fn embedder_for(
            &self,
            namespace: &str,
            space: [u8; 16],
        ) -> Result<Option<Arc<dyn Dispatcher>>, TenantEmbedderResolutionError> {
            assert_eq!((namespace, space), ("acme", self.space.into()));
            if self.busy.load(Ordering::Relaxed) {
                return Err(TenantEmbedderResolutionError::CredentialLookup(
                    LlmCredentialError::StoresBusy,
                ));
            }
            Ok(Some(self.tenant.clone()))
        }
    }

    struct Summary;

    impl Summarizer for Summary {
        fn enabled(&self) -> bool {
            true
        }

        fn summarize<'a>(
            &'a self,
            _: &'a str,
            _: &'a [&'a str],
        ) -> Pin<Box<dyn Future<Output = Result<String, SummarizerError>> + 'a>> {
            Box::pin(async { Ok("summary".into()) })
        }
    }

    #[test]
    fn credential_overload_defers_consolidation_summary() {
        brain_ops::test_support::run_in_glommio(|| async {
            let dir = tempfile::tempdir().unwrap();
            let operator = Arc::new(CountingEmbedder::default());
            let tenant = Arc::new(CountingEmbedder::default());
            let crate::test_support::ShardParts {
                shard,
                stores,
                index,
                hnsw_writer,
            } = crate::test_support::shard_parts(dir.path());
            let writer = Arc::new(RealWriterHandle::new(stores.clone(), hnsw_writer));
            let executor =
                crate::test_support::executor_over(&stores, index, operator.clone(), writer);
            let now = now_unix_nanos();
            let wtxn = shard.write_txn().unwrap();
            let namespace =
                brain_metadata::namespace::namespace_intern_or_get(&wtxn, "acme", now).unwrap();
            wtxn.commit().unwrap();
            let store = stores.get(namespace).unwrap();
            let space = SpaceId(Uuid::from_bytes([0xA1; 16]));
            let mut sources = Vec::new();
            for _ in 0..2 {
                let id = executor.writer.reserve_memory_id(namespace).await.unwrap();
                let wtxn = store.write_txn().unwrap();
                wtxn.open_table(MEMORIES_TABLE)
                    .unwrap()
                    .insert(
                        id.to_be_bytes(),
                        MemoryMetadata::new_active(
                            id,
                            namespace,
                            space,
                            SessionId(1),
                            id.slot(),
                            id.version(),
                            None,
                            brain_core::TrustTier::Observed,
                            MemoryKind::Episodic,
                            [0; 16],
                            0.5,
                            16,
                            now,
                        ),
                    )
                    .unwrap();
                let mut vector = [0.0; VECTOR_DIM];
                vector[0] = 1.0;
                brain_metadata::memory_frames::append_memory_frame(&store, &wtxn, id, &vector)
                    .unwrap();
                wtxn.commit().unwrap();
                sources.push(id);
            }

            let resolver = Arc::new(Resolver {
                busy: AtomicBool::new(true),
                space,
                tenant: tenant.clone(),
            });
            let ctx = WorkerContext {
                ops: Rc::new(
                    brain_ops::test_support::ops_context_for_tests_owning_tempdir(executor)
                        .with_tenant_embedder_resolver(Some(resolver.clone())),
                ),
                shutdown: Arc::new(AtomicBool::new(false)),
            };
            let worker = ConsolidationWorker::new(Arc::new(Summary));

            assert_eq!(
                worker
                    .run_cycle(&ctx)
                    .await
                    .expect("overload defers consolidation"),
                0
            );
            assert_eq!(operator.0.load(Ordering::Relaxed), 0);
            assert_eq!(tenant.0.load(Ordering::Relaxed), 0);
            assert!(!any_already_consolidated(&ctx, &sources).unwrap());

            resolver.busy.store(false, Ordering::Relaxed);
            assert_eq!(worker.run_cycle(&ctx).await.unwrap(), 1);
            assert_eq!(operator.0.load(Ordering::Relaxed), 0);
            assert_eq!(tenant.0.load(Ordering::Relaxed), 1);
            for id in sources {
                assert!(any_already_consolidated(&ctx, &[id]).unwrap());
            }
        });
    }
}
