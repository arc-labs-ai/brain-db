//! Production `SemanticRetriever` impl.
//!
//! The trait + value types live in `brain-index::semantic_retriever`
//! (kept free of `brain-metadata` so brain-index stays
//! native-buildable on macOS). The impl ties together:
//!
//! - `brain-embed::Dispatcher` — for the `SemanticQuery::Text` path.
//! - `brain-index::SharedHnsw` — substrate memory HNSW
//!   reader handle.
//! - `brain-index::StatementHnswIndex` — statement HNSW, populated by
//!   the statement-embedding worker. A production shard wires it; it
//!   is `None` only in a fixture built without one.
//! - `brain-index::HypeHnswIndex` and
//!   `brain-index::StatementQuestionHnswIndex` — the two
//!   question-bridge pools, unioned into the memory and statement
//!   lanes respectively when wired.
//! - `brain-planner`'s `NamespaceStores` — for HNSW filter push-down over
//!   `MemoryMetadata` rows. Every row this retriever reads belongs to one
//!   namespace and lives in that namespace's own database, so each read
//!   resolves its store from the namespace the call already carries: a
//!   filter's `namespace_id`, a per-space graph's key, or a `MemoryId`'s own
//!   namespace field. A retriever bound to the shard store reads a file no
//!   tenant write ever touched, which returns nothing and reports nothing.

use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use brain_core::MemoryId;
use brain_embed::Dispatcher;
use brain_index::hype_hnsw::HypeHnswIndex;
use brain_index::statement_hnsw::StatementHnswIndex;
use brain_index::statement_question_hnsw::StatementQuestionHnswIndex;
use brain_index::{
    ensure_embedder_match, project_memory_hits, project_statement_hits, validate_semantic_filters,
    HnswIndex, IndexParams, RankedItem, RankedItemId, SemanticError, SemanticFilters,
    SemanticQuery, SemanticRetriever, SemanticRetrieverConfig, SemanticScope, SharedHnsw,
    SpaceVectorSource, SEMANTIC_EF_SEARCH_MAX, VECTOR_DIM,
};
use brain_metadata::tables::memory::{
    space_timeline_prefix_space, MemoryMetadata, MEMORIES_BY_SPACE_TIMELINE_TABLE, MEMORIES_TABLE,
    SPACE_TIMELINE_KEY_LEN,
};
use brain_metadata::tables::memory_payload::MemoryPayloadError;
use brain_metadata::tables::statement::STATEMENTS_TABLE;
use brain_metadata::tables::vector_pointer::{
    SealedUnder, VectorPointer, MEMORY_VECTOR_POINTERS_TABLE,
};
use brain_metadata::FrameCrypto;
use brain_planner::executor::context::{NamespaceStores, SharedMetadataDb};
use brain_storage::frames::writer::FrameKey;
use futures_lite::future::block_on;
use parking_lot::RwLock;

use super::frame_reader::FrameReader;
use super::space_scan::{Liveness, ScanError, ScanReport};

#[cfg(test)]
thread_local! {
    static TRACE_TIP_READS: Cell<usize> = const { Cell::new(0) };
}

/// Live ids admitted from the same metadata snapshot as the frame pointers.
struct ExactScanLiveness(HashSet<u128>);

impl Liveness for ExactScanLiveness {
    fn is_live(&self, row_id: u128) -> bool {
        self.0.contains(&row_id)
    }
}

/// Refresh only rows whose segment was absent. A row still pointing to that
/// segment is a storage fault. Score each available row exactly once.
fn rescore_with_pointer_refresh<L: Liveness>(
    reader: &FrameReader<'_>,
    liveness: &L,
    pointers: &[(u128, VectorPointer, FrameKey)],
    query: &[f32; VECTOR_DIM],
    threshold: f32,
    top_k: usize,
    mut refresh: impl FnMut(
        &[(u128, u64)],
    ) -> Result<Vec<(u128, VectorPointer, FrameKey)>, MemoryPayloadError>,
) -> Result<(Vec<(u128, f32)>, ScanReport), ScanError> {
    use brain_metadata::memory_frames::VECTOR_RELOCATION_RETRIES;

    let (mut hits, mut report) = reader.rescore(liveness, pointers, query, threshold, top_k)?;
    if report.absent_segment_rows.is_empty() {
        return Ok((hits, report));
    }
    for attempt in 0..=VECTOR_RELOCATION_RETRIES {
        let absent = std::mem::take(&mut report.absent_segment_rows);
        let fresh = refresh(&absent)?;
        if fresh.is_empty() {
            break;
        }
        let missing: HashMap<_, _> = absent.into_iter().collect();
        for &(id, pointer, _) in &fresh {
            if missing.get(&id) == Some(&pointer.segment) {
                return Err(MemoryPayloadError::AbsentVectorSegment {
                    memory_id: MemoryId::from_raw(id),
                    segment: pointer.segment,
                }
                .into());
            }
        }
        if attempt == VECTOR_RELOCATION_RETRIES {
            return Err(MemoryPayloadError::VectorRelocationLimit {
                memory_id: MemoryId::from_raw(fresh[0].0),
            }
            .into());
        }

        let fresh_live = ExactScanLiveness(fresh.iter().map(|(id, _, _)| *id).collect());
        let (retry_hits, retry) = reader.rescore(&fresh_live, &fresh, query, threshold, top_k)?;
        report.absent_segment_rows = retry.absent_segment_rows;
        report.rows_retried_after_reclamation = report
            .rows_retried_after_reclamation
            .saturating_add(retry.rows_scored);
        report.frames_opened = report.frames_opened.saturating_add(retry.frames_opened);
        report.frames_refused = report.frames_refused.saturating_add(retry.frames_refused);
        report.rows_absent = report.rows_absent.saturating_add(retry.rows_absent);
        report.rows_scored = report.rows_scored.saturating_add(retry.rows_scored);
        report.rows_dropped_dead = report
            .rows_dropped_dead
            .saturating_add(retry.rows_dropped_dead);
        hits.extend(retry_hits);
        hits.sort_by(|a, b| {
            let order = if a.1 == b.1 {
                std::cmp::Ordering::Equal
            } else {
                b.1.total_cmp(&a.1)
            };
            order.then_with(|| a.0.cmp(&b.0))
        });
        hits.truncate(top_k);
        if report.absent_segment_rows.is_empty() {
            break;
        }
    }
    Ok((hits, report))
}

#[cfg(test)]
thread_local! {
    static BEFORE_EXACT_FRAME_SCAN: std::cell::RefCell<Option<Box<dyn FnOnce()>>> = const { std::cell::RefCell::new(None) };
    static AFTER_EXACT_POINTER_REFRESH: std::cell::RefCell<Option<Box<dyn FnOnce()>>> = const { std::cell::RefCell::new(None) };
}

thread_local! {
    static FRAME_SCORE_NANOS: Cell<Option<u64>> = const { Cell::new(None) };
}

/// Attribute the shared cosine arithmetic separately from frame retrieval.
/// The scope restores its caller's timing state even when a frame read fails.
struct FrameScoreTimer {
    previous: Option<u64>,
}

impl FrameScoreTimer {
    fn start() -> Self {
        Self {
            previous: FRAME_SCORE_NANOS.with(|nanos| nanos.replace(Some(0))),
        }
    }

    fn nanos(&self) -> u64 {
        FRAME_SCORE_NANOS.with(|nanos| nanos.get().unwrap_or(0))
    }
}

impl Drop for FrameScoreTimer {
    fn drop(&mut self) {
        FRAME_SCORE_NANOS.with(|nanos| nanos.set(self.previous));
    }
}

/// Cap on a space's scan cost (live rows plus unreclaimed tombstones) for
/// the exact brute-force lane. At or below this, a single-space memory query
/// does an exact cosine scan of that space's own stored vectors
/// (recall = 1.0, where the filtered shared-HNSW walk
/// misses a sparse tenant at high selectivity). Above it the space is served
/// by its own HNSW graph, which keeps the walk inside one tenant's vectors
/// at a fraction of the scan's cost. This threshold is a fixed constant
/// because the `[index]` TOML surface does not yet carry an index-tuning
/// block, and the value is calibrated by the recall probe.
pub const SPACE_BRUTEFORCE_MAX: u64 = 20_000;

/// Whether a read scoped to exactly one space admits soft-forgotten
/// memories.
///
/// It does not. Both single-space lanes — the exact scan and the space's own
/// graph — enumerate the space's own timeline, and a FORGET removes a
/// memory's timeline row, so a forgotten memory is outside what the space
/// lists. `include_tombstoned` therefore widens the namespace-wide lane,
/// where the shared graph still carries a forgotten memory's node, and
/// does not widen a single-space read. Without this the two single-space
/// lanes would answer the same request differently: the exact scan can
/// never reach a forgotten memory, while a graph folded before the FORGET
/// keeps its node and can.
const SINGLE_SPACE_INCLUDE_TOMBSTONED: bool = false;

/// Vectors one [`BrainSemanticRetriever::warm_space_graphs`] call folds, across
/// every resident graph. It bounds how long the warm pass holds the shard's
/// executor between yields — at the measured 1.1 ms per vector, roughly 18 ms.
pub const SPACE_GRAPH_WARM_BUDGET: usize = 16;

/// Rows a query folds into a space's own graph to absorb writes that landed
/// since the graph last covered the space.
///
/// Building a space's graph is work proportional to the space — tens of
/// thousands of vectors — and belongs to
/// [`BrainSemanticRetriever::warm_space_graphs`], never to a caller. Keeping a
/// built graph current is work proportional to the writes between two of a
/// space's own reads, which is a handful, and a space that had to wait for a
/// warm pass to absorb each write would spend its writing life on the shared
/// path. So a query folds up to this many outstanding rows and answers from
/// its own graph; a space with more outstanding than this is handed to the
/// warm pass and served by the shared graph until it is covered.
const SPACE_GRAPH_CATCHUP_MAX: usize = 4;

/// Resident bytes the per-space graphs may hold across every space on a
/// shard, when the machine would not say what it has.
///
/// A node costs one full-precision vector plus its edge lists; the budget is
/// divided by that to get the node ceiling, so it holds whatever
/// `VECTOR_DIM` is in force.
pub const SPACE_HNSW_BUDGET_FALLBACK_BYTES: usize = 512 * 1024 * 1024;

/// The budget this process installed, or `None` while nothing has.
static SPACE_HNSW_BUDGET: std::sync::OnceLock<usize> = std::sync::OnceLock::new();

/// Install the resident budget the per-space graphs divide between them.
///
/// Takes effect for graphs admitted after the call; a graph already resident
/// keeps its nodes until eviction reaches it. The first call wins and every
/// later one is refused, so every shard in the process reads one budget.
/// Returns whether this call is the one that installed it.
///
/// A budget below one space's worth of nodes is raised to that, because a
/// budget no space can clear refuses every graph and hands every tenant to
/// the shared walk.
pub fn install_space_graph_budget(bytes: usize) -> bool {
    SPACE_HNSW_BUDGET
        .set(bytes.max(SPACE_HNSW_MIN_BUDGET_BYTES))
        .is_ok()
}

/// Bytes the per-space graphs may hold across every space on this shard.
fn space_hnsw_budget_bytes() -> usize {
    *SPACE_HNSW_BUDGET
        .get()
        .unwrap_or(&SPACE_HNSW_BUDGET_FALLBACK_BYTES)
}

/// The smallest budget a shard runs the per-space graphs with: one space at
/// the row count above which a space needs a graph at all.
const SPACE_HNSW_MIN_BUDGET_BYTES: usize =
    (SPACE_BRUTEFORCE_MAX as usize + 1) * SPACE_HNSW_BYTES_PER_NODE;

/// Bytes one graph node occupies: the full-precision vector it stores plus
/// its edge lists, at the shipped `m` of 16. The edge allowance is rounded up,
/// so the derived ceiling is reached before the budget is spent rather than
/// after.
const SPACE_HNSW_BYTES_PER_NODE: usize = VECTOR_DIM * 4 + 1024;

/// Spaces that may hold a graph at once.
///
/// Derived from the budget rather than fixed: a space reaches this cache only
/// with more rows than `SPACE_BRUTEFORCE_MAX` — at or below that a query
/// scans the space exactly and needs no graph — so the budget divides into
/// however many spaces of that size it holds, and never fewer than one.
fn space_hnsw_max_spaces() -> usize {
    (space_hnsw_max_nodes() / (SPACE_BRUTEFORCE_MAX as usize + 1)).max(1)
}

/// Nodes the per-space graphs may hold across every space on a shard. A space
/// whose row count alone exceeds this keeps the shared path.
fn space_hnsw_max_nodes() -> usize {
    space_hnsw_budget_bytes() / SPACE_HNSW_BYTES_PER_NODE
}

/// Payload-open refusals cannot supply a graph node. A missing row or a
/// storage failure is retryable and must never satisfy coverage.
fn vector_will_not_open(error: &MemoryPayloadError) -> bool {
    match error {
        MemoryPayloadError::NoSubjectKey
        | MemoryPayloadError::NoSpaceKey
        | MemoryPayloadError::Unreadable
        | MemoryPayloadError::VariantMismatch
        | MemoryPayloadError::SubjectUnnamed => true,
        MemoryPayloadError::NoRow
        | MemoryPayloadError::Storage(_)
        | MemoryPayloadError::AbsentVectorSegment { .. }
        | MemoryPayloadError::VectorRelocationLimit { .. } => false,
    }
}

/// One space's own HNSW graph, holding only that space's vectors.
struct SpaceGraph {
    index: HnswIndex,
    /// Query ordinal of the last read or fold — the eviction order.
    last_used: u64,
    /// Timeline key the warm pass last folded. Its next scan starts after
    /// this key, so warming a space costs one pass over its timeline rather
    /// than one pass per chunk.
    warm_cursor: Option<Vec<u8>>,
    /// The warm pass has reached the end of the space's timeline and has
    /// nothing left to fold. A query's coverage proof clears it whenever the
    /// graph is missing a row the timeline lists, which is what picks up a
    /// backdated write, a restored row, or a row whose vector had not landed.
    /// The flag only steers the warm pass; a query never trusts it and proves
    /// coverage from the start of the timeline every time.
    warm_complete: bool,
}

/// The per-space graphs resident on this shard, keyed by
/// `(namespace_id, space_id)`. Derived state: an entry may be dropped at any
/// time and the space's next query rebuilds it.
struct SpaceGraphCache {
    graphs: HashMap<(u32, [u8; 16]), SpaceGraph>,
    /// Monotonic query ordinal stamped into `last_used`.
    clock: u64,
}

impl SpaceGraphCache {
    fn new() -> Self {
        Self {
            graphs: HashMap::new(),
            clock: 0,
        }
    }

    fn drop_space(&mut self, namespace_id: u32, space: [u8; 16]) -> bool {
        self.graphs.remove(&(namespace_id, space)).is_some()
    }

    fn resident_nodes(&self) -> usize {
        self.graphs.values().map(|graph| graph.index.len()).sum()
    }

    /// Borrow a space's graph, building an empty one when the space has none.
    /// Returns `None` when `rows` exceeds the resident node ceiling — such a
    /// space keeps the shared path.
    fn entry(
        &mut self,
        key: (u32, [u8; 16]),
        rows: usize,
        params: IndexParams,
    ) -> Option<&mut SpaceGraph> {
        self.clock = self.clock.saturating_add(1);
        let clock = self.clock;
        if !self.graphs.contains_key(&key) {
            if rows > space_hnsw_max_nodes() {
                return None;
            }
            while self.graphs.len() >= space_hnsw_max_spaces()
                || self.resident_nodes().saturating_add(rows) > space_hnsw_max_nodes()
            {
                let (&oldest, _) = self.graphs.iter().min_by_key(|(_, g)| g.last_used)?;
                self.graphs.remove(&oldest);
            }
            let index = HnswIndex::with_capacity_hint(params, rows).ok()?;
            self.graphs.insert(
                key,
                SpaceGraph {
                    index,
                    last_used: clock,
                    warm_cursor: None,
                    warm_complete: false,
                },
            );
        }
        let graph = self.graphs.get_mut(&key)?;
        graph.last_used = clock;
        Some(graph)
    }

    /// The resident graphs that still have rows to fold, most recently
    /// queried first — so the warm pass serves the tenant somebody is
    /// querying before one that has gone quiet. A space holds a graph only
    /// because a query asked for it, and eviction cancels its warming, so
    /// this is bounded by [`space_hnsw_max_spaces`].
    fn warm_order(&self) -> Vec<(u32, [u8; 16])> {
        let mut keys: Vec<(u32, [u8; 16])> = self
            .graphs
            .iter()
            .filter(|(_, graph)| !graph.warm_complete)
            .map(|(key, _)| *key)
            .collect();
        keys.sort_by_key(|key| std::cmp::Reverse(self.graphs[key].last_used));
        keys
    }
}

/// Production `SemanticRetriever` impl.
///
/// Cheap to `Clone` — every field is `Arc`-like.
#[derive(Clone)]
pub struct BrainSemanticRetriever {
    embedder: Arc<dyn Dispatcher>,
    memory_index: SharedHnsw,
    statement_index: Option<Arc<RwLock<StatementHnswIndex>>>,
    /// Optional HyPE pool. When wired, a memory-scope search also probes
    /// the hypothetical-question embeddings with the same query vector and
    /// unions the best-per-memory hits into the direct cosine hits —
    /// surfacing memories the user's phrasing matches only via a generated
    /// question. `None` means the shard has no HyPE index (disabled, or no
    /// LLM tier to generate questions).
    hype_index: Option<Arc<RwLock<HypeHnswIndex>>>,
    /// Optional per-statement question-bridge pool. When wired, a
    /// statement-scope search also probes the templated-question embeddings
    /// and unions the best-per-statement hits into the direct statement
    /// cosine hits — the per-statement analogue of `hype_index`. A hit is a
    /// `StatementId`, which the RECALL projector maps back to its evidence
    /// memory. `None` when the bridge capability is off.
    statement_question_index: Option<Arc<RwLock<StatementQuestionHnswIndex>>>,
    /// Resolves a namespace to the database holding its rows. A tenant's
    /// memories, statements and space-registry rows are in that tenant's own
    /// file, never in the shard store, so every read below picks its store
    /// from the namespace the call carries.
    stores: NamespaceStores,
    /// The embedding model the shard's indexes were built with, read
    /// from the arena header at boot. A cue embedded by any other model
    /// scores as noise against these vectors and is refused before any
    /// index is read. `None` on a retriever with no shard behind it —
    /// test fixtures and mocks — which refuses nothing.
    active_model_fp: Option<[u8; 16]>,
    /// Per-space HNSW graphs for spaces too large to scan exactly. Derived
    /// from redb on demand; shared by every clone of this retriever.
    space_graphs: Arc<RwLock<SpaceGraphCache>>,
}

impl BrainSemanticRetriever {
    #[must_use]
    pub fn new(
        embedder: Arc<dyn Dispatcher>,
        memory_index: SharedHnsw,
        statement_index: Option<Arc<RwLock<StatementHnswIndex>>>,
        stores: NamespaceStores,
    ) -> Self {
        Self {
            embedder,
            memory_index,
            statement_index,
            hype_index: None,
            statement_question_index: None,
            stores,
            active_model_fp: None,
            space_graphs: Arc::new(RwLock::new(SpaceGraphCache::new())),
        }
    }

    /// The database holding `namespace`'s rows.
    ///
    /// Resolution is fallible and never falls back: a namespace whose store
    /// cannot be opened yields an error rather than another namespace's
    /// store, so no read can answer out of a tenant it was not scoped to.
    fn store(&self, namespace: u32) -> Result<SharedMetadataDb, SemanticError> {
        self.stores
            .get(brain_core::NamespaceId::from(namespace))
            .map_err(|e| {
                SemanticError::Internal(format!("namespace store {namespace} unopenable: {e}"))
            })
    }

    /// Drop this space's cached graph and its copies of the vectors, if resident.
    /// Only spaces above the scan cap (live rows plus unreclaimed tombstones)
    /// acquire entries; for a typical small space this is a no-op. Shared HNSW
    /// vectors behind tombstones and index snapshots remain until a rebuild.
    /// Returns whether an entry was dropped. Cache removal is infallible.
    pub fn drop_space_graph(&self, namespace_id: u32, space: [u8; 16]) -> bool {
        self.space_graphs.write().drop_space(namespace_id, space)
    }

    #[cfg(test)]
    fn space_graph_nodes(&self, namespace_id: u32, space_bytes: [u8; 16]) -> Option<usize> {
        self.space_graphs
            .read()
            .graphs
            .get(&(namespace_id, space_bytes))
            .map(|graph| graph.index.len())
    }

    /// Bind the retriever to the embedding model the shard's indexes
    /// hold. Production shards pass the model their arena holds;
    /// without it the retriever cannot tell a cue from another model
    /// apart and scores it anyway.
    #[must_use]
    pub fn with_active_model_fp(mut self, fp: [u8; 16]) -> Self {
        self.active_model_fp = Some(fp);
        self
    }

    /// Wire the per-statement question-bridge pool. Without this a statement
    /// search uses only direct statement cosine; with it, question-bridge
    /// hits are unioned in (recall-additive). Set by production shards when
    /// the bridge capability is enabled.
    #[must_use]
    pub fn with_statement_question_index(
        mut self,
        index: Arc<RwLock<StatementQuestionHnswIndex>>,
    ) -> Self {
        self.statement_question_index = Some(index);
        self
    }

    /// Wire the HyPE question-vector pool. Without this call a memory
    /// search uses only direct passage cosine; with it, HyPE hits are
    /// unioned in (recall-additive). Production shards set it when HyPE is
    /// enabled; tests and substrate-only deployments leave it unset.
    #[must_use]
    pub fn with_hype_index(mut self, hype_index: Arc<RwLock<HypeHnswIndex>>) -> Self {
        self.hype_index = Some(hype_index);
        self
    }

    fn embed(&self, query: &SemanticQuery) -> Result<Box<[f32; VECTOR_DIM]>, SemanticError> {
        match query {
            SemanticQuery::Vector(v) => Ok(v.clone()),
            // BGE asymmetric retrieval: the retrieval
            // SemanticRetriever's query path applies the retrieval prefix.
            // The cache keys on input text so this doesn't collide with
            // any stored passage embedding for the same surface.
            SemanticQuery::Text(text) => block_on(self.embedder.embed_query(text))
                .map(Box::new)
                .map_err(|e| SemanticError::EmbedderFailure(e.to_string())),
        }
    }

    /// Named-space recall on the shard read path tries each space's durable
    /// exact scan or resident HNSW graph independently. The shared shard graph
    /// serves namespace-wide recall, calls without per-space routing, and
    /// named spaces their own lanes could not serve.
    fn search_memory(
        &self,
        vector: &[f32; VECTOR_DIM],
        config: &SemanticRetrieverConfig,
        filters: &SemanticFilters,
        arena: Option<&dyn SpaceVectorSource>,
    ) -> Result<Vec<RankedItem>, SemanticError> {
        // Per-space lanes. A query that names its spaces serves each one from
        // that space's own vectors — an exact cosine scan when its scan cost
        // fits the row cap, the space's own HNSW graph when it exceeds it.
        // The shared graph misses a sparse tenant at high
        // selectivity. The lanes run when the shard read path is active
        // (`arena.is_some()` — the arena handle is the read-path marker, not
        // the vector source; see below).
        //
        // Each named space is decided on its own: a space whose lane declines
        // — missing registry row, too large to hold a resident graph, or no
        // registry entry — is handed to the shared HNSW walk below,
        // which then runs over exactly the spaces that need it. A fused read
        // (the caller's own space together with the namespace's reserved
        // knowledge space) therefore keeps the exact lane for whichever of the
        // two can serve it rather than dropping both to the shared walk.
        //
        // The arena is the routing signal. The exact lane reads durable frames
        // selected by metadata pointers.
        let mut lanes: Vec<Vec<RankedItem>> = Vec::new();
        let mut shared_spaces: Vec<brain_core::SpaceId> = filters.space_ids.clone();
        if arena.is_some() && !filters.space_ids.is_empty() {
            shared_spaces.clear();
            for space in &filters.space_ids {
                let one = narrow_to_space(filters, *space);
                let space_bytes: [u8; 16] = Into::<[u8; 16]>::into(*space);
                let trace_started = super::read_trace::enabled().then(std::time::Instant::now);
                let mut graph_read = None;
                let hits = match self.space_row_count(filters.namespace_id, space_bytes)? {
                    None => None,
                    Some(rows) if rows <= SPACE_BRUTEFORCE_MAX => {
                        self.brute_force_memory(vector, config, &one)?
                    }
                    Some(rows) => {
                        graph_read =
                            trace_started.map(|_| self.trace_tip(filters.namespace_id, *space));
                        self.per_space_memory(vector, config, &one, rows)?
                    }
                };
                match hits {
                    Some(hits) => {
                        if let (Some(tip), Some(started)) = (graph_read, trace_started) {
                            self.record_graph_read(
                                *space,
                                tip,
                                "resident_hnsw",
                                "covered",
                                hits.len() as u64,
                                started,
                            );
                        }
                        lanes.push(hits);
                    }
                    None => shared_spaces.push(*space),
                }
            }
            if shared_spaces.is_empty() {
                return Ok(merge_space_lanes(lanes, config.top_k));
            }
        }

        // The shared walk covers the spaces no per-space lane served. An empty
        // set here means the request named no space at all (a namespace-wide
        // read), which the walk reads as "any space in the namespace".
        let shared_started = super::read_trace::enabled().then(std::time::Instant::now);
        let shared_filters = narrow_to_spaces(filters, shared_spaces);
        let filters = &shared_filters;
        let shared_tips = shared_started.map(|_| {
            filters
                .space_ids
                .iter()
                .map(|space| self.trace_tip(filters.namespace_id, *space))
                .collect::<Vec<_>>()
        });

        let namespace_id = filters.namespace_id;
        let store = self.store(namespace_id)?;
        let rtxn = store
            .read_txn()
            .map_err(|e| SemanticError::Internal(format!("read_txn: {e}")))?;
        let table = rtxn
            .open_table(MEMORIES_TABLE)
            .map_err(|e| SemanticError::Internal(format!("open MEMORIES_TABLE: {e}")))?;

        let space_filter: HashSet<[u8; 16]> =
            filters.space_ids.iter().map(|a| (*a).into()).collect();
        let kind_filter = filters.memory_kind.map(memory_kind_to_u8);
        let created_range = filters.created_at_ms.clone();
        let session_filter = filters.session_ids.clone();
        let include_tombstoned = filters.include_tombstoned;

        let id_passes = |id: MemoryId| -> bool {
            let key = id.raw().to_be_bytes();
            let Some(row_guard) = table.get(&key).ok().flatten() else {
                return false;
            };
            memory_row_passes(
                &row_guard.value(),
                namespace_id,
                &space_filter,
                kind_filter,
                created_range.as_ref(),
                &session_filter,
                include_tombstoned,
            )
        };

        let ef = resolve_probe_ef(
            config.ef_search,
            config.top_k,
            self.memory_index.len(),
            self.memory_index.params().ef_factor,
        );
        let hits = self
            .memory_index
            .search(vector, config.top_k, Some(ef), id_passes);
        let mut direct = project_memory_hits(hits, config.similarity_threshold);

        // HyPE union: probe the question-vector pool with the same query
        // vector, keep only hits that pass the same metadata filters as
        // the direct lane, and merge best-per-memory. Recall-additive — a
        // direct hit is never dropped; a memory found only via HyPE joins
        // the lane. Done while the read txn + table are still open so the
        self.apply_hype_union(&mut direct, vector, config, filters, &table);
        if let (Some(started), Some(tips)) = (shared_started, shared_tips) {
            for (space, tip) in filters.space_ids.iter().zip(tips) {
                let space_bytes: [u8; 16] = (*space).into();
                let hits = direct
                    .iter()
                    .filter(|hit| match hit.id {
                        RankedItemId::Memory(id) => table
                            .get(&id.to_be_bytes())
                            .ok()
                            .flatten()
                            .is_some_and(|row| row.value().space_id_bytes == space_bytes),
                        _ => false,
                    })
                    .count() as u64;
                self.record_graph_read(*space, tip, "shared_hnsw", "unknown", hits, started);
            }
        }
        drop(rtxn);

        lanes.push(direct);
        Ok(merge_space_lanes(lanes, config.top_k))
    }

    fn trace_tip(
        &self,
        namespace_id: u32,
        space: brain_core::SpaceId,
    ) -> Option<brain_storage::frames::Tip> {
        #[cfg(test)]
        TRACE_TIP_READS.with(|reads| reads.set(reads.get() + 1));
        self.stores
            .namespace_paths(namespace_id.into())
            .ok()
            .and_then(|paths| brain_storage::frames::segment::read_tip(&paths.space(space)).ok())
    }

    /// Graph walks report their strategy and hits without claiming frame-scan counters.
    fn record_graph_read(
        &self,
        space: brain_core::SpaceId,
        tip: Option<brain_storage::frames::Tip>,
        strategy: &'static str,
        coverage: &'static str,
        hits: u64,
        started: std::time::Instant,
    ) {
        super::read_trace::record_space(super::read_trace::SpaceRead {
            space: space.into(),
            tip: tip.unwrap_or_else(brain_storage::frames::Tip::empty),
            coverage: if tip.is_some() {
                coverage
            } else {
                "tip_unavailable"
            },
            strategy,
            frames_opened: 0,
            rows_scored: 0,
            rows_dropped_dead: 0,
            hits,
            micros: u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX),
        });
    }

    /// The space's scan cost from the SPACES registry: live rows plus
    /// unreclaimed tombstones. This gates exact scans against the space's
    /// own graph or the shared graph. `None` when the space has no registry row.
    ///
    /// The registry row is the namespace's own, so it is read from the
    /// namespace's own store. Read from the shard store it is always absent,
    /// which routes every single-space query into an exact scan of a store
    /// that holds no rows at all.
    fn space_row_count(
        &self,
        namespace_id: u32,
        space_bytes: [u8; 16],
    ) -> Result<Option<u64>, SemanticError> {
        let store = self.store(namespace_id)?;
        let rtxn = store
            .read_txn()
            .map_err(|e| SemanticError::Internal(format!("read_txn: {e}")))?;
        let count = brain_metadata::space_get(&rtxn, namespace_id, space_bytes)
            .map_err(|e| SemanticError::Internal(format!("space_get: {e}")))?
            .map(|meta| meta.rows_scanned());
        if count.is_none() {
            tracing::debug!(
                target: "brain_ops::semantic_retriever",
                namespace_id,
                "brute-force fallthrough: space registry row absent",
            );
        }
        Ok(count)
    }

    /// Serve a single-space memory query from that space's own HNSW graph.
    ///
    /// The graph holds only this space's vectors, so the walk is unfiltered
    /// by space and does not widen its fetch to find a sparse tenant among
    /// every other tenant's vectors.
    ///
    /// Coverage is proved on every query, never assumed: the space's timeline
    /// keyspace is scanned and the query is answered only if the graph holds
    /// every readable vector it lists. A payload that refuses to open counts
    /// as covered; a storage failure or an absent row or vector does not.
    /// Nothing here assumes timeline keys only ever grow,
    /// so a backdated write, a clock step, or a restored row re-inserted at
    /// its original time leaves the graph uncovered like any other missing
    /// row. A memory forgotten after it was folded keeps its node and is
    /// dropped from results by the metadata predicate.
    ///
    /// **No query builds the graph.** A query folds at most
    /// [`SPACE_GRAPH_CATCHUP_MAX`] outstanding rows, and only to absorb the
    /// writes that landed since the graph last covered the space. A space with
    /// more outstanding than that is handed to
    /// [`BrainSemanticRetriever::warm_space_graphs`] and served by the shared
    /// path meanwhile, so construction never lands on the request lane.
    ///
    /// `rows` includes live rows and unreclaimed tombstones, so the graph's
    /// budget covers every stored memory row.
    ///
    /// Returns `Ok(None)` — the caller falls through to the shared graph —
    /// when the space is too large to hold a resident graph, or when the graph
    /// still needs a build to cover every readable vector the timeline lists.
    fn per_space_memory(
        &self,
        vector: &[f32; VECTOR_DIM],
        config: &SemanticRetrieverConfig,
        filters: &SemanticFilters,
        rows: u64,
    ) -> Result<Option<Vec<RankedItem>>, SemanticError> {
        let namespace_id = filters.namespace_id;
        let space_bytes: [u8; 16] = Into::<[u8; 16]>::into(filters.space_ids[0]);
        let store = self.store(namespace_id)?;
        let rtxn = store
            .read_txn()
            .map_err(|e| SemanticError::Internal(format!("read_txn: {e}")))?;
        let mut cache = self.space_graphs.write();
        let Some(graph) = cache.entry(
            (namespace_id, space_bytes),
            usize::try_from(rows).unwrap_or(usize::MAX),
            self.memory_index.params(),
        ) else {
            tracing::debug!(
                target: "brain_ops::semantic_retriever",
                namespace_id,
                rows,
                "per-space graph declined: space exceeds the resident node budget",
            );
            return Ok(None);
        };

        let timeline_t = rtxn
            .open_table(MEMORIES_BY_SPACE_TIMELINE_TABLE)
            .map_err(|e| SemanticError::Internal(format!("open timeline table: {e}")))?;
        let prefix = space_timeline_prefix_space(namespace_id, space_bytes);
        let upper = prefix_successor(&prefix);
        let lower_bound: std::ops::Bound<&[u8]> = std::ops::Bound::Included(&prefix[..]);
        let upper_bound: std::ops::Bound<&[u8]> = match &upper {
            Some(u) => std::ops::Bound::Excluded(u.as_slice()),
            None => std::ops::Bound::Unbounded,
        };
        let range = timeline_t
            .range::<&[u8]>((lower_bound, upper_bound))
            .map_err(|e| SemanticError::Internal(format!("timeline range: {e}")))?;
        // One reader for the coverage proof: only payload-open refusals count
        // as covered without a node. Missing rows, storage failures and vectors
        // that have not landed leave the graph uncovered and retryable.
        let vectors = brain_metadata::memory_frames::MemoryFrameReader::new(
            &store,
            &rtxn,
            brain_metadata::RowScope::from_bytes(namespace_id, space_bytes),
        );
        let mut outstanding = Vec::with_capacity(SPACE_GRAPH_CATCHUP_MAX);
        let mut needs_build = false;
        for entry in range {
            let (key, _) =
                entry.map_err(|e| SemanticError::Internal(format!("timeline entry: {e}")))?;
            let key = key.value();
            if key.len() != SPACE_TIMELINE_KEY_LEN {
                continue;
            }
            let id = MemoryId::from_raw(u128::from_be_bytes(key[36..52].try_into().unwrap()));
            if graph.index.contains(id) {
                continue;
            }
            let v = match vectors.get(id) {
                Ok(Some(vector)) => Some(vector),
                Err(error) if vector_will_not_open(&error) => continue,
                Ok(None) | Err(_) => None,
            };
            if outstanding.len() == SPACE_GRAPH_CATCHUP_MAX {
                needs_build = true;
                break;
            }
            outstanding.push((id, v));
        }

        // Catch-up folds only a bounded set of readable, decoded vectors.
        if !needs_build {
            for (id, v) in outstanding {
                let Some(v) = v else {
                    needs_build = true;
                    break;
                };
                graph
                    .index
                    .insert(id, &v)
                    .map_err(|e| SemanticError::Internal(format!("space graph insert: {e}")))?;
            }
        }

        if needs_build {
            // Hand the space to the warm pass from the start of its timeline:
            // an outstanding row may sit behind the cursor, which is what a
            // backdated write or a restored row looks like here.
            graph.warm_cursor = None;
            graph.warm_complete = false;
            tracing::debug!(
                target: "brain_ops::semantic_retriever",
                namespace_id,
                folded = graph.index.len(),
                rows,
                "per-space graph build pending: rows left to fold",
            );
            drop(cache);
            return Ok(None);
        }

        let memories = rtxn
            .open_table(MEMORIES_TABLE)
            .map_err(|e| SemanticError::Internal(format!("open MEMORIES_TABLE: {e}")))?;
        let space_filter: HashSet<[u8; 16]> =
            filters.space_ids.iter().map(|a| (*a).into()).collect();
        let kind_filter = filters.memory_kind.map(memory_kind_to_u8);
        let created_range = filters.created_at_ms.clone();
        let session_filter = filters.session_ids.clone();
        let id_passes = |id: MemoryId| -> bool {
            let key = id.raw().to_be_bytes();
            let Some(row) = memories.get(&key).ok().flatten() else {
                return false;
            };
            memory_row_passes(
                &row.value(),
                namespace_id,
                &space_filter,
                kind_filter,
                created_range.as_ref(),
                &session_filter,
                // A single-space read reaches live memories only. See
                // `SINGLE_SPACE_INCLUDE_TOMBSTONED`.
                SINGLE_SPACE_INCLUDE_TOMBSTONED,
            )
        };
        let ef = resolve_probe_ef(
            config.ef_search,
            config.top_k,
            graph.index.len(),
            graph.index.params().ef_factor,
        );
        let hits = graph
            .index
            .search(vector, config.top_k, Some(ef), id_passes);
        let mut direct = project_memory_hits(hits, config.similarity_threshold);
        self.apply_hype_union(&mut direct, vector, config, filters, &memories);
        drop(rtxn);
        drop(cache);
        Ok(Some(direct))
    }

    /// Fold vectors into the per-space graphs a query asked for, and report
    /// how many were folded.
    ///
    /// This is where a space's own graph is built. A query never builds one —
    /// it marks the space and takes the shared path, so index construction
    /// costs a caller nothing. The warm pass serves the most recently queried
    /// space first and stops after `budget` vectors so the shard's executor
    /// is handed back; a background driver calls it until it reports `0`,
    /// which means no resident graph has anything left to fold.
    ///
    /// A space whose row has no stored vector yet is left for the next call —
    /// the row is folded once its vector lands. Nothing here decides whether
    /// a graph may answer a query: a query proves coverage against the
    /// space's whole timeline every time, so a partly folded graph is never
    /// read.
    pub fn warm_space_graphs(&self, budget: usize) -> usize {
        let mut cache = self.space_graphs.write();
        let mut folded = 0usize;
        for (namespace_id, space_bytes) in cache.warm_order() {
            if folded >= budget {
                break;
            }
            // A graph's cache key names the namespace that asked for it, so
            // the rows it folds are read from that namespace's own store. A
            // store that will not open skips this space for the pass rather
            // than folding another tenant's rows into it.
            let Ok(store) = self.stores.get(brain_core::NamespaceId::from(namespace_id)) else {
                continue;
            };
            let Ok(rtxn) = store.read_txn() else {
                continue;
            };
            let Ok(timeline_t) = rtxn.open_table(MEMORIES_BY_SPACE_TIMELINE_TABLE) else {
                continue;
            };
            // One reader per space, not one per row folded.
            let vectors = brain_metadata::memory_frames::MemoryFrameReader::new(
                &store,
                &rtxn,
                brain_metadata::RowScope::from_bytes(namespace_id, space_bytes),
            );
            let Some(graph) = cache.graphs.get_mut(&(namespace_id, space_bytes)) else {
                continue;
            };
            let prefix = space_timeline_prefix_space(namespace_id, space_bytes);
            let upper = prefix_successor(&prefix);
            let lower: std::ops::Bound<&[u8]> = match graph.warm_cursor.as_ref() {
                Some(cursor) => std::ops::Bound::Excluded(cursor.as_slice()),
                None => std::ops::Bound::Included(&prefix[..]),
            };
            let upper: std::ops::Bound<&[u8]> = match &upper {
                Some(u) => std::ops::Bound::Excluded(u.as_slice()),
                None => std::ops::Bound::Unbounded,
            };
            let Ok(range) = timeline_t.range::<&[u8]>((lower, upper)) else {
                continue;
            };
            let mut exhausted = true;
            for entry in range {
                let Ok((key, _)) = entry else {
                    exhausted = false;
                    break;
                };
                let key = key.value().to_vec();
                if key.len() != SPACE_TIMELINE_KEY_LEN {
                    graph.warm_cursor = Some(key);
                    continue;
                }
                let id = MemoryId::from_raw(u128::from_be_bytes(key[36..52].try_into().unwrap()));
                if graph.index.contains(id) {
                    graph.warm_cursor = Some(key);
                    continue;
                }
                let v = match vectors.get(id) {
                    Ok(Some(vector)) => vector,
                    Err(error) if vector_will_not_open(&error) => {
                        // Open refusals cannot be folded. Storage failures
                        // and absent rows keep the cursor retryable below.
                        tracing::warn!(
                            target: "brain_ops::semantic_retriever",
                            namespace_id,
                            memory_id = id.raw(),
                            %error,
                            "per-space graph warm: stored vector did not open; skipping this row",
                        );
                        graph.warm_cursor = Some(key);
                        continue;
                    }
                    Ok(None) => {
                        exhausted = false;
                        break;
                    }
                    Err(error) => {
                        tracing::warn!(
                            target: "brain_ops::semantic_retriever",
                            namespace_id,
                            memory_id = id.raw(),
                            %error,
                            "per-space graph warm: stored vector read failed; retrying this row",
                        );
                        exhausted = false;
                        break;
                    }
                };
                if graph.index.insert(id, &v).is_err() {
                    exhausted = false;
                    break;
                }
                graph.warm_cursor = Some(key);
                folded += 1;
                if folded >= budget {
                    exhausted = false;
                    break;
                }
            }
            if exhausted {
                graph.warm_complete = true;
                tracing::debug!(
                    target: "brain_ops::semantic_retriever",
                    namespace_id,
                    nodes = graph.index.len(),
                    "per-space graph warm: space covered",
                );
            }
        }
        drop(cache);
        folded
    }

    /// Exact-cosine scan of one space's own vectors.
    ///
    /// Precondition: `filters.space_ids.len() == 1` and the caller has
    /// established the space's row count is at or below
    /// `SPACE_BRUTEFORCE_MAX`. It range-scans that space's timeline and reads
    /// each candidate's row once for liveness and sealing identity. Live rows
    /// with pointers are scored together, authenticating each frame once.
    /// Rows without pointers have no reachable vector and are skipped. Stores
    /// written before frames must be rebuilt; no backward compatibility is offered.
    /// Tombstoned rows are excluded (see [`SINGLE_SPACE_INCLUDE_TOMBSTONED`]).
    /// It scores exact cosine, keeps hits clearing the threshold, and applies the
    /// **same HyPE union** the shared path applies — the entire reason this
    /// lane lives in the retriever, so single-space paraphrase recall is
    /// never dropped.
    ///
    /// Rows whose segment is absent get a fresh row and pointer read and are
    /// rescored with up to `VECTOR_RELOCATION_RETRIES` replacement reads.
    /// A fresh pointer naming the same absent segment yields `AbsentVectorSegment`.
    /// A placement still changing after the budget yields `VectorRelocationLimit`.
    /// Either error fails this exact scan with no hits.
    fn brute_force_memory(
        &self,
        vector: &[f32; VECTOR_DIM],
        config: &SemanticRetrieverConfig,
        filters: &SemanticFilters,
    ) -> Result<Option<Vec<RankedItem>>, SemanticError> {
        let namespace_id = filters.namespace_id;
        let space_bytes: [u8; 16] = Into::<[u8; 16]>::into(filters.space_ids[0]);

        let trace_tip = super::read_trace::enabled()
            .then(|| self.trace_tip(namespace_id, filters.space_ids[0]));
        let store = self.store(namespace_id)?;
        let rtxn = store
            .read_txn()
            .map_err(|e| SemanticError::Internal(format!("read_txn: {e}")))?;

        let timeline_t = rtxn
            .open_table(MEMORIES_BY_SPACE_TIMELINE_TABLE)
            .map_err(|e| SemanticError::Internal(format!("open timeline table: {e}")))?;

        let prefix = space_timeline_prefix_space(namespace_id, space_bytes);
        let upper = prefix_successor(&prefix);
        let lower_bound: std::ops::Bound<&[u8]> = std::ops::Bound::Included(&prefix[..]);
        let upper_bound: std::ops::Bound<&[u8]> = match &upper {
            Some(u) => std::ops::Bound::Excluded(u.as_slice()),
            None => std::ops::Bound::Unbounded,
        };

        let range = timeline_t
            .range::<&[u8]>((lower_bound, upper_bound))
            .map_err(|e| SemanticError::Internal(format!("timeline range: {e}")))?;

        // The row supplies both liveness and the subject sealing identity.
        // Pointers and rows are read in this one metadata snapshot.
        let memories_t = rtxn
            .open_table(MEMORIES_TABLE)
            .map_err(|e| SemanticError::Internal(format!("open MEMORIES_TABLE: {e}")))?;

        let pointers_t = rtxn
            .open_table(MEMORY_VECTOR_POINTERS_TABLE)
            .map_err(|e| SemanticError::Internal(format!("open vector pointers: {e}")))?;
        let scope = brain_metadata::RowScope::from_bytes(namespace_id, space_bytes);
        let mut pointers = Vec::new();
        let mut live = ExactScanLiveness(HashSet::new());

        // Vector costs include pointer lookup, frame grouping, read, open,
        // decode and frame hit selection. Cosine arithmetic is timed inside
        // the shared scorer and excluded from those vector costs.
        let scan_started = std::time::Instant::now();
        let mut flag_nanos: u64 = 0;
        let mut vector_nanos: u64 = 0;
        let mut score_nanos: u64 = 0;
        let mut hits: Vec<(MemoryId, f32)> = Vec::new();
        // Report metadata candidates and frame placements independently.
        let mut candidates: usize = 0;
        let mut resolved: usize = 0;
        let mut rows_refused: usize = 0;
        for entry in range {
            let (k, _v) =
                entry.map_err(|e| SemanticError::Internal(format!("timeline entry: {e}")))?;
            let key = k.value();
            if key.len() != SPACE_TIMELINE_KEY_LEN {
                continue;
            }
            // Session scope is carried inline in the key (bytes 28..36) —
            // no extra row lookup needed to honour `session_ids`.
            if !filters.session_ids.is_empty() {
                let mut sid = [0u8; 8];
                sid.copy_from_slice(&key[28..36]);
                if !filters.session_ids.contains(&u64::from_be_bytes(sid)) {
                    continue;
                }
            }
            let mut idb = [0u8; 16];
            idb.copy_from_slice(&key[36..52]);
            let id = MemoryId::from_raw(u128::from_be_bytes(idb));

            // Tombstone gate: a single-space read reaches live memories only
            // (see `SINGLE_SPACE_INCLUDE_TOMBSTONED`), so a soft-forgotten
            // row is excluded whatever the request asked for. A missing row
            // means the memory is gone (hard forget) — skip it.
            let flag_started = std::time::Instant::now();
            let row = memories_t
                .get(&id.to_be_bytes())
                .map(|guard| guard.map(|guard| guard.value()));
            flag_nanos = flag_nanos.saturating_add(
                u64::try_from(flag_started.elapsed().as_nanos()).unwrap_or(u64::MAX),
            );
            let row = match row {
                Ok(Some(row)) if row.is_active() => row,
                Ok(_) => continue,
                Err(e) => return Err(SemanticError::Internal(format!("memory row read: {e}"))),
            };
            candidates += 1;

            let vector_started = std::time::Instant::now();
            let pointer = match pointers_t.get(&id.to_be_bytes()) {
                Ok(Some(pointer)) => match VectorPointer::from_bytes(pointer.value()) {
                    Ok(pointer) => Some(pointer),
                    Err(error) => {
                        tracing::warn!(?id, %error, "invalid vector pointer; skipping row");
                        continue;
                    }
                },
                Ok(None) => None,
                Err(error) => {
                    tracing::warn!(?id, %error, "unreachable vector pointer; skipping row");
                    continue;
                }
            };
            if row.namespace_id != namespace_id || row.space_id_bytes != space_bytes {
                // A timeline entry cannot admit another space's payload.
                rows_refused += 1;
                resolved += 1;
                vector_nanos = vector_nanos.saturating_add(
                    u64::try_from(vector_started.elapsed().as_nanos()).unwrap_or(u64::MAX),
                );
                continue;
            }
            if let Some(pointer) = pointer {
                if (pointer.sealed_under == SealedUnder::Subject) != row.subject().is_some() {
                    // Erasure can remove the subject before reclaiming its
                    // pointer. Never substitute the space key for that subject.
                    rows_refused += 1;
                    resolved += 1;
                    vector_nanos = vector_nanos.saturating_add(
                        u64::try_from(vector_started.elapsed().as_nanos()).unwrap_or(u64::MAX),
                    );
                    continue;
                }
                let key = FrameKey {
                    space: scope.space(),
                    subject: row.subject(),
                };
                live.0.insert(id.raw());
                pointers.push((id.raw(), pointer, key));
                vector_nanos = vector_nanos.saturating_add(
                    u64::try_from(vector_started.elapsed().as_nanos()).unwrap_or(u64::MAX),
                );
                continue;
            }

            vector_nanos = vector_nanos.saturating_add(
                u64::try_from(vector_started.elapsed().as_nanos()).unwrap_or(u64::MAX),
            );
        }

        let mut frame_report = ScanReport::default();
        if !pointers.is_empty() {
            let vector_started = std::time::Instant::now();
            if let Some(keys) = store.subject_keys() {
                let paths = self
                    .stores
                    .namespace_paths(namespace_id.into())
                    .map_err(|e| SemanticError::Internal(format!("frame namespace paths: {e}")))?
                    .space(scope.space());
                let reader =
                    FrameReader::new(&paths, FrameCrypto::new(scope, keys), "memory_embedding");
                let timer = FrameScoreTimer::start();
                #[cfg(test)]
                BEFORE_EXACT_FRAME_SCAN.with(|hook| {
                    if let Some(hook) = hook.borrow_mut().take() {
                        hook();
                    }
                });
                let (frame_hits, report) = rescore_with_pointer_refresh(
                    &reader,
                    &live,
                    &pointers,
                    vector,
                    config.similarity_threshold,
                    config.top_k,
                    |absent| {
                        let fresh = store
                            .read_txn()
                            .map_err(|e| MemoryPayloadError::Storage(e.to_string()))?;
                        let memories = fresh
                            .open_table(MEMORIES_TABLE)
                            .map_err(|e| MemoryPayloadError::Storage(e.to_string()))?;
                        let mut refreshed = Vec::with_capacity(absent.len());
                        for &(raw, _) in absent {
                            let id = MemoryId::from_raw(raw);
                            let Some(row) = memories
                                .get(id.to_be_bytes())
                                .map_err(|e| MemoryPayloadError::Storage(e.to_string()))?
                            else {
                                continue;
                            };
                            let row = row.value();
                            if !row.is_active()
                                || row.namespace_id != namespace_id
                                || row.space_id_bytes != space_bytes
                            {
                                continue;
                            }
                            let Some(pointer) =
                                brain_metadata::memory_vector_pointer_get(&fresh, id)
                                    .map_err(|e| MemoryPayloadError::Storage(e.to_string()))?
                            else {
                                continue;
                            };
                            if (pointer.sealed_under == SealedUnder::Subject)
                                != row.subject().is_some()
                            {
                                continue;
                            }
                            refreshed.push((
                                raw,
                                pointer,
                                FrameKey {
                                    space: scope.space(),
                                    subject: row.subject(),
                                },
                            ));
                        }
                        #[cfg(test)]
                        AFTER_EXACT_POINTER_REFRESH.with(|hook| {
                            let callback = hook.borrow_mut().take();
                            if let Some(callback) = callback {
                                callback();
                            }
                        });
                        Ok(refreshed)
                    },
                )
                .map_err(|e| SemanticError::Internal(format!("single-space frame scan: {e}")))?;
                let frame_score_nanos = timer.nanos();
                drop(timer);
                score_nanos = score_nanos.saturating_add(frame_score_nanos);
                vector_nanos = vector_nanos.saturating_add(
                    u64::try_from(vector_started.elapsed().as_nanos())
                        .unwrap_or(u64::MAX)
                        .saturating_sub(frame_score_nanos),
                );
                hits.extend(
                    frame_hits
                        .into_iter()
                        .map(|(id, score)| (MemoryId::from_raw(id), score)),
                );
                frame_report = report;
            } else {
                // No key source refuses every requested frame, just as an
                // absent payload key refuses a sealed value. No graph fallback.
                frame_report.frames_refused = pointers
                    .iter()
                    .map(|(_, pointer, _)| (pointer.segment, pointer.frame_offset))
                    .collect::<HashSet<_>>()
                    .len() as u64;
                vector_nanos = vector_nanos.saturating_add(
                    u64::try_from(vector_started.elapsed().as_nanos()).unwrap_or(u64::MAX),
                );
            }
            // A key refusal is covered: erasure must not send the query to
            // a shared graph that still holds the refused vectors.
            resolved += pointers.len();
            if frame_report.frames_refused > 0 {
                tracing::warn!(
                    target: "brain_ops::semantic_retriever",
                    namespace_id,
                    frames_refused = frame_report.frames_refused,
                    "single-space scan: frames did not open; their candidates dropped",
                );
            }
        }
        let scan_micros = scan_started.elapsed().as_micros();

        // Exact top-k: sort descending, break ties deterministically on id.
        hits.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.raw().cmp(&b.0.raw()))
        });
        hits.truncate(config.top_k);
        let mut direct = project_memory_hits(hits, config.similarity_threshold);
        if let Some(tip) = trace_tip {
            let coverage =
                tip.map(|tip| super::scan_plan::coverage(tip, brain_storage::frames::Tip::empty()));
            super::read_trace::record_space(super::read_trace::SpaceRead {
                space: space_bytes,
                tip: tip.unwrap_or_else(brain_storage::frames::Tip::empty),
                coverage: coverage
                    .as_ref()
                    .map_or("tip_unavailable", super::read_trace::coverage_name),
                strategy: super::read_trace::strategy_name(super::scan_plan::Strategy::ExactScan {
                    frames: tip.map_or(0, |tip| tip.frames),
                }),
                frames_opened: frame_report.frames_opened,
                rows_scored: frame_report.rows_scored,
                rows_dropped_dead: frame_report.rows_dropped_dead,
                hits: direct.len() as u64,
                micros: u64::try_from(scan_micros).unwrap_or(u64::MAX),
            });
        }

        let hype_started = std::time::Instant::now();
        self.apply_hype_union(&mut direct, vector, config, filters, &memories_t);
        let hype_micros = hype_started.elapsed().as_micros();

        tracing::debug!(
            target: "brain_ops::semantic_retriever",
            namespace_id,
            candidates,
            resolved,
            rows_refused,
            rows_retried_after_reclamation = frame_report.rows_retried_after_reclamation,
            frames_opened = frame_report.frames_opened,
            frames_refused = frame_report.frames_refused,
            scan_micros,
            liveness_micros = flag_nanos / 1_000,
            vector_micros = vector_nanos / 1_000,
            score_micros = score_nanos / 1_000,
            hype_micros,
            "single-space scan stage costs",
        );
        drop(rtxn);

        Ok(Some(direct))
    }

    /// Union HyPE question-vector hits into a memory lane's direct hits.
    /// Probes the hypothetical-question pool with the same query vector,
    /// keeps only hits clearing the threshold and passing the same metadata
    /// filters the direct lane applied, and merges best-per-memory.
    /// Recall-additive: a direct hit is never dropped and never demoted.
    fn apply_hype_union(
        &self,
        direct: &mut Vec<RankedItem>,
        vector: &[f32; VECTOR_DIM],
        config: &SemanticRetrieverConfig,
        filters: &SemanticFilters,
        memories: &redb::ReadOnlyTable<[u8; 16], MemoryMetadata>,
    ) {
        let Some(hype) = self.hype_index.as_ref() else {
            return;
        };
        let measure = tracing::enabled!(
            target: "brain_ops::semantic_retriever",
            tracing::Level::DEBUG
        );
        // The probe includes the index read lock, one question-graph walk,
        // question-to-memory reduction, sorting, and the memory top-k cut.
        // The index returns distinct memories; raw question counts stay
        // inside the index and are not represented by this count.
        let probe_started = measure.then(std::time::Instant::now);
        // Thread the planner-escalated ef into the companion probe too —
        // otherwise it silently falls back to the index default (64) and
        // cannot widen its beam on large/low-selectivity shards the way the
        // sibling memory probe does.
        let raw = hype
            .read()
            .search_with_ef(vector, config.top_k, Some(config.ef_search))
            .unwrap_or_default();
        let probe_nanos = probe_started
            .map(|started| u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX));
        let probe_memories = raw.len();
        let namespace_id = filters.namespace_id;
        let filter_started = measure.then(std::time::Instant::now);
        let space_filter: HashSet<[u8; 16]> =
            filters.space_ids.iter().map(|a| (*a).into()).collect();
        let kind_filter = filters.memory_kind.map(memory_kind_to_u8);
        let created_range = filters.created_at_ms.clone();
        let session_filter = filters.session_ids.clone();
        let filter_setup_nanos = filter_started
            .map(|started| u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX));
        // Each returned memory is checked against its row's liveness and
        // the caller's metadata scope after clearing the score threshold.
        let mut resolve_nanos: u64 = 0;
        let filtered: Vec<(MemoryId, f32)> = raw
            .into_iter()
            .filter(|(id, score)| {
                let resolve_started = measure.then(std::time::Instant::now);
                let passes = *score >= config.similarity_threshold
                    && memories
                        .get(&id.raw().to_be_bytes())
                        .ok()
                        .flatten()
                        .map(|g| {
                            memory_row_passes(
                                &g.value(),
                                namespace_id,
                                &space_filter,
                                kind_filter,
                                created_range.as_ref(),
                                &session_filter,
                                filters.include_tombstoned,
                            )
                        })
                        .unwrap_or(false);
                if let Some(started) = resolve_started {
                    resolve_nanos = resolve_nanos.saturating_add(
                        u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX),
                    );
                }
                passes
            })
            .collect();
        // Merge time includes best-per-memory reduction, direct score
        // lifting, ordering bridge-only memories, and the final top-k cut.
        let merge_started = measure.then(std::time::Instant::now);
        let contribution = merge_memory_hits(direct, filtered, config.top_k);
        if let (Some(probe_nanos), Some(filter_setup_nanos), Some(started)) =
            (probe_nanos, filter_setup_nanos, merge_started)
        {
            let merge_nanos = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
            tracing::debug!(
                target: "brain_ops::semantic_retriever",
                namespace_id,
                probe_memories = u64::try_from(probe_memories).unwrap_or(u64::MAX),
                distinct_memories = u64::try_from(contribution.distinct_memories)
                    .unwrap_or(u64::MAX),
                new_memories = u64::try_from(contribution.new_memories).unwrap_or(u64::MAX),
                added_memories = u64::try_from(contribution.added_memories).unwrap_or(u64::MAX),
                probe_micros = probe_nanos / 1_000,
                filter_setup_micros = filter_setup_nanos / 1_000,
                resolve_micros = resolve_nanos / 1_000,
                merge_micros = merge_nanos / 1_000,
                "hype union stage costs",
            );
        }
    }

    fn search_statement(
        &self,
        vector: &[f32; VECTOR_DIM],
        config: &SemanticRetrieverConfig,
        filters: &SemanticFilters,
    ) -> Result<Vec<RankedItem>, SemanticError> {
        let Some(handle) = self.statement_index.as_ref() else {
            // Statement HNSW corpus may be empty in
            // v1 until the embedding worker is wired. Silent
            // empty result, not an error.
            return Ok(Vec::new());
        };
        // Tenant wall, as the memory lane applies it: the statement HNSW is
        // shared by every tenant on the shard and has no filtered search, so
        // over-fetch and keep only live rows in the caller's namespace (and
        // space, when one is set). Without this a foreign tenant's statements
        // fill top-k; they were dropped later, but only after crowding out
        // the caller's own candidates.
        let fetch = config
            .top_k
            .saturating_mul(4)
            .clamp(config.top_k, SEMANTIC_EF_SEARCH_MAX);
        let ef = config.ef_search.max(fetch).min(SEMANTIC_EF_SEARCH_MAX);
        let store = self.store(filters.namespace_id)?;
        let rtxn = store
            .read_txn()
            .map_err(|e| SemanticError::Internal(format!("read_txn: {e}")))?;
        let table = rtxn
            .open_table(STATEMENTS_TABLE)
            .map_err(|e| SemanticError::Internal(format!("open STATEMENTS_TABLE: {e}")))?;
        let space_filter: HashSet<[u8; 16]> =
            filters.space_ids.iter().map(|a| (*a).into()).collect();
        let session_filter = filters.session_ids.clone();
        let passes = |id: brain_core::StatementId| -> bool {
            let Some(row) = table.get(&id.to_bytes()).ok().flatten() else {
                return false;
            };
            let row = row.value();
            row.namespace_id == filters.namespace_id
                && (filters.include_tombstoned || row.tombstoned == 0)
                && (space_filter.is_empty() || space_filter.contains(&row.space_id_bytes))
                // Session scope, as the memory lane applies it: an empty
                // filter admits every session, otherwise the statement must
                // carry one of the sessions named. Session `0` is the
                // selectable "carries no session" value, admitted only when a
                // filter names it.
                && (session_filter.is_empty() || session_filter.contains(&row.session_id))
        };

        let guard = handle.read();
        let hits: Vec<(brain_core::StatementId, f32)> = guard
            .search_with_ef(vector, fetch, Some(ef))
            .map_err(|e| SemanticError::Internal(format!("statement search: {e}")))?
            .into_iter()
            .filter(|(id, _)| passes(*id))
            .take(config.top_k)
            .collect();
        let mut direct = project_statement_hits(hits, config.similarity_threshold);

        // Question-bridge union: probe the templated-question pool with the
        // same query vector, keep hits clearing the threshold, and union
        // best-per-statement. A bridge-only statement (no direct cosine hit)
        // joins the lane — that is the phrasing-gap recall the bridge exists
        // for. Each hit's `StatementId` is mapped back to its evidence memory
        // by the RECALL projector.
        if let Some(bridge) = self.statement_question_index.as_ref() {
            // Thread the planner-escalated ef into the question-bridge probe
            // too, matching the primary statement probe above (which already
            // passes config.ef_search); the default-64 fallback would leave
            // the bridge unable to widen its beam. Clamped to ef_search_max
            // (500) = the planner cap, so it never errors.
            let raw = bridge
                .read()
                .search_with_ef(vector, fetch, Some(ef))
                .unwrap_or_default();
            // Retrieval boosting only needs "which statement is relevant", not
            // which slot — the slot is consumed by the separate slot-projection
            // grounded path (`statement_slot_hits_for_query`), not this
            // recall-additive statement union. Drop the slot here.
            let raw: Vec<(brain_core::StatementId, f32)> = raw
                .into_iter()
                .filter(|(id, _slot, _)| passes(*id))
                .map(|(id, _slot, score)| (id, score))
                .collect();
            merge_statement_hits(&mut direct, raw, config.similarity_threshold, config.top_k);
        }
        Ok(direct)
    }
}

impl SemanticRetriever for BrainSemanticRetriever {
    fn retrieve(
        &self,
        query: &SemanticQuery,
        scope: SemanticScope,
        config: &SemanticRetrieverConfig,
        arena: Option<&dyn SpaceVectorSource>,
    ) -> Result<Vec<RankedItem>, SemanticError> {
        validate_semantic_filters(&config.filters.0, scope)?;
        // The cue must come from the model that produced the indexed
        // vectors. Checked before the embed and before any index read,
        // so a cross-model query contributes no scores to fusion at all.
        if let Some(active) = self.active_model_fp {
            ensure_embedder_match(self.embedder.fingerprint(), active)?;
        }
        if config.ef_search > SEMANTIC_EF_SEARCH_MAX {
            return Err(SemanticError::QueryParseFailed(format!(
                "ef_search {} exceeds cap {SEMANTIC_EF_SEARCH_MAX}",
                config.ef_search
            )));
        }
        let t_embed = std::time::Instant::now();
        let vector = self.embed(query)?;
        let embed_us = t_embed.elapsed().as_micros();

        let t_search = std::time::Instant::now();
        let result = match scope {
            // Brute-force is Memory-only: `Both` (typed-graph QUERY /
            // entity-anchored) keeps the shared-HNSW path, so it passes
            // `None` for the arena.
            SemanticScope::Memory => self.search_memory(&vector, config, &config.filters.0, arena),
            SemanticScope::Statement => self.search_statement(&vector, config, &config.filters.0),
            SemanticScope::Both => {
                let memory = self.search_memory(&vector, config, &config.filters.0, None)?;
                let statement = self.search_statement(&vector, config, &config.filters.0)?;
                Ok(merge_and_rerank(memory, statement, config))
            }
        };
        let search_us = t_search.elapsed().as_micros();

        // Surface the embed/search split. The 50→1000 ms budget bump
        // hides the embed cost from the WARN; this debug line lets an
        // operator confirm whether a slow recall is embedder-bound,
        // index-bound, or filter-bound.
        tracing::debug!(
            target: "brain_ops::semantic_retriever",
            ?scope,
            embed_us = embed_us as u64,
            search_us = search_us as u64,
            "semantic retrieve timing",
        );
        result
    }

    fn warm_space_graphs(&self, budget: usize) -> usize {
        BrainSemanticRetriever::warm_space_graphs(self, budget)
    }

    fn vector_for(
        &self,
        id: brain_core::MemoryId,
    ) -> Result<Option<[f32; VECTOR_DIM]>, SemanticError> {
        let store = self.store(id.namespace().raw())?;
        let rtxn = store
            .read_txn()
            .map_err(|e| SemanticError::Internal(format!("read_txn: {e}")))?;
        brain_metadata::memory_frames::read_memory_frame(&store, &rtxn, id)
            .map_err(|_| SemanticError::PayloadUnreadable)
    }

    fn hype_scores_for_query(&self, query: &[f32; VECTOR_DIM], k: usize) -> Vec<(MemoryId, f32)> {
        // One HNSW probe of the hypothetical-question pool, collapsed to the
        // best cosine per memory. `None` (no HyPE index wired: disabled, or no
        // LLM tier) yields no answer-lead signal — the read path then keeps its
        // existing order untouched.
        let Some(hype) = self.hype_index.as_ref() else {
            return Vec::new();
        };
        hype.read().search(query, k).unwrap_or_default()
    }

    fn statement_slot_hits_for_query(
        &self,
        query: &[f32; VECTOR_DIM],
        k: usize,
    ) -> Vec<(brain_core::StatementId, brain_core::Slot, f32)> {
        // One probe of the per-statement question-bridge pool, collapsed to the
        // best cosine per (statement, slot). `None` (no bridge index wired)
        // yields no slot-projection signal, so the grounded read keeps its
        // existing predicate-embedding path.
        let Some(bridge) = self.statement_question_index.as_ref() else {
            return Vec::new();
        };
        bridge.read().search(query, k).unwrap_or_default()
    }
}

/// Whether a memory row clears the active semantic filters. Shared by the
/// direct HNSW visit closure and the HyPE-hit post-filter so both lanes
/// apply identical namespace / space / kind / created-range / context scoping.
fn memory_row_passes(
    row: &MemoryMetadata,
    namespace_id: u32,
    space_filter: &HashSet<[u8; 16]>,
    kind_filter: Option<u8>,
    created_range: Option<&std::ops::RangeInclusive<u64>>,
    session_filter: &[u64],
    include_tombstoned: bool,
) -> bool {
    // Tenant wall: unconditional. A row from a different namespace never
    // surfaces in the vector lane, regardless of any other filter.
    if row.namespace_id != namespace_id {
        return false;
    }
    // Tombstone gate: a soft-forgotten row's HNSW node lingers until the
    // next rebuild, so exclude it here (unless explicitly requested) to keep
    // the semantic lane consistent with the graph/lexical lanes and to stop
    // tombstoned candidates from crowding live matches out of the ef window.
    if !include_tombstoned && !row.is_active() {
        return false;
    }
    if !space_filter.is_empty() && !space_filter.contains(&row.space_id_bytes) {
        return false;
    }
    if let Some(kind) = kind_filter {
        if row.kind != kind {
            return false;
        }
    }
    if let Some(range) = created_range {
        let ms = row.created_at_unix_nanos / 1_000_000;
        if !range.contains(&ms) {
            return false;
        }
    }
    // The session filter is the last predicate: an empty filter admits every
    // session, otherwise the row must belong to one of the sessions named.
    session_filter.is_empty() || session_filter.contains(&row.session_id)
}

/// Union HyPE hits into the direct cosine hits: recall-additive, and
/// non-displacing. A memory found only through the
/// hypothetical-question pool is appended behind every direct hit, in
/// HyPE-score order, and is never promoted above one; a memory both
/// lanes surfaced keeps its direct position and takes the stronger of
/// the two scores, so downstream fusion sees the better signal.
/// `direct` arrives sorted descending by cosine and that order survives
/// in the head. The result is truncated to `top_k`.
/// The same filter narrowed to one space.
fn narrow_to_space(filters: &SemanticFilters, space: brain_core::SpaceId) -> SemanticFilters {
    SemanticFilters {
        space_ids: vec![space],
        ..filters.clone()
    }
}

/// The same filter narrowed to a set of spaces. An empty set is the
/// namespace-wide scope the lanes read as "any space".
fn narrow_to_spaces(
    filters: &SemanticFilters,
    spaces: Vec<brain_core::SpaceId>,
) -> SemanticFilters {
    SemanticFilters {
        space_ids: spaces,
        ..filters.clone()
    }
}

/// Order the lane's two corpora into the one ranked list fusion consumes.
///
/// Each corpus arrives ranked among itself, and the two are interleaved
/// one for one with the memory taking the earlier slot. The merged list is
/// never ordered by score across the two corpora: a statement cosine and a
/// memory cosine are not comparable, because a statement is a single
/// clause and a memory a whole passage, so the same cue scores
/// systematically higher against the shorter text. Interleaving bounds
/// what a statement hit can cost a memory at one rank position, so the
/// best-matching memory reaches fusion at rank 1 or 2 whatever the
/// statement corpus scored.
///
/// `top_k` therefore takes about half its slots from each corpus, and a
/// memory is never crowded out of the pool by the statement corpus being
/// the larger of the two.
fn merge_and_rerank(
    memory: Vec<RankedItem>,
    statement: Vec<RankedItem>,
    config: &SemanticRetrieverConfig,
) -> Vec<RankedItem> {
    let mut combined: Vec<RankedItem> = Vec::with_capacity(memory.len() + statement.len());
    let mut memory = memory.into_iter();
    let mut statement = statement.into_iter();
    loop {
        let (m, s) = (memory.next(), statement.next());
        if m.is_none() && s.is_none() {
            break;
        }
        combined.extend(m);
        combined.extend(s);
    }
    combined.truncate(config.top_k);
    for (i, item) in combined.iter_mut().enumerate() {
        item.rank = (i as u32) + 1;
    }
    combined
}

/// Merge the hits several per-space lanes produced into one ranked list.
///
/// Each lane reserves `top_k / lanes.len()` answer slots for its best-scoring
/// distinct hits. A lane with fewer such hits contributes all of them.
/// Unfilled reservations and the division remainder go to the best scores
/// across all lanes. When the budget covers every lane, neither the caller's
/// own space nor the knowledge space can shut the other's distinct hits out.
/// With more lanes than slots, the reservation is zero and score decides the
/// entire answer.
///
/// An id seen twice keeps its best score and belongs to its first-seen lane
/// for reservations. The answer is ordered by descending score, with equal
/// scores keeping first-seen lane and hit order. Ranks are renumbered from 1
/// for rank fusion. Nothing depends on hash iteration order.
///
/// A single lane keeps its order, ranks, and payloads, truncated to `top_k`.
/// Its order carries the direct / question-bridge structure
/// [`merge_memory_hits`] built.
fn merge_space_lanes(mut lanes: Vec<Vec<RankedItem>>, top_k: usize) -> Vec<RankedItem> {
    if lanes.len() <= 1 {
        let mut only = lanes.pop().unwrap_or_default();
        only.truncate(top_k);
        return only;
    }
    let lane_floor = top_k / lanes.len();
    // Equal scores retain first-seen lane and hit order.
    let mut seen: HashMap<RankedItemId, usize> = HashMap::new();
    // Each distinct hit belongs to the first lane that produced it.
    let mut merged: Vec<(usize, RankedItem)> = Vec::new();
    for (lane, item) in lanes
        .iter()
        .enumerate()
        .flat_map(|(lane, hits)| hits.iter().map(move |hit| (lane, hit)))
    {
        match seen.get(&item.id) {
            Some(&at) => {
                if item.score > merged[at].1.score {
                    merged[at].1.score = item.score;
                }
            }
            None => {
                seen.insert(item.id, merged.len());
                merged.push((
                    lane,
                    RankedItem {
                        id: item.id,
                        rank: 0,
                        score: item.score,
                        snippet: None,
                    },
                ));
            }
        }
    }
    merged.sort_by(|a, b| b.1.score.total_cmp(&a.1.score));
    let mut lane_counts = vec![0; lanes.len()];
    let mut reserved = vec![false; merged.len()];
    let mut remaining = top_k;
    // Each lane reserves its best scores before the shared budget is spent.
    for (at, (lane, _)) in merged.iter().enumerate() {
        if lane_counts[*lane] < lane_floor {
            reserved[at] = true;
            lane_counts[*lane] += 1;
            remaining -= 1;
        }
    }
    let mut merged: Vec<RankedItem> = merged
        .into_iter()
        .enumerate()
        .filter_map(|(at, (_, item))| {
            if reserved[at] {
                return Some(item);
            }
            if remaining == 0 {
                return None;
            }
            remaining -= 1;
            Some(item)
        })
        .collect();
    for (i, item) in merged.iter_mut().enumerate() {
        item.rank = u32::try_from(i + 1).unwrap_or(u32::MAX);
    }
    merged
}

#[derive(Debug, Default, PartialEq, Eq)]
struct HypeUnionContribution {
    /// Distinct memories surviving the HyPE score and metadata gates.
    distinct_memories: usize,
    /// Surviving HyPE memories absent from the direct head before its cut.
    new_memories: usize,
    /// HyPE-only memories retained by the final top-k cut.
    added_memories: usize,
}

fn merge_memory_hits(
    direct: &mut Vec<RankedItem>,
    hype: Vec<(MemoryId, f32)>,
    top_k: usize,
) -> HypeUnionContribution {
    if hype.is_empty() {
        direct.truncate(top_k);
        return HypeUnionContribution::default();
    }
    // Best HyPE score per memory.
    let mut hype_by_id: HashMap<MemoryId, f32> = HashMap::new();
    for (id, score) in hype {
        hype_by_id
            .entry(id)
            .and_modify(|cur| {
                if score > *cur {
                    *cur = score;
                }
            })
            .or_insert(score);
    }
    let distinct_memories = hype_by_id.len();
    // Collision: lift a direct hit's score to max(direct, hype) without
    // moving it, and note which ids are already in the direct head.
    let mut direct_ids: HashSet<MemoryId> = HashSet::new();
    for item in direct.iter_mut() {
        if let RankedItemId::Memory(m) = item.id {
            direct_ids.insert(m);
            if let Some(hs) = hype_by_id.get(&m) {
                if *hs > item.score {
                    item.score = *hs;
                }
            }
        }
    }
    // HyPE-only memories (not already in the direct head), descending by
    // HyPE score, appended after the direct hits.
    let mut hype_only: Vec<(MemoryId, f32)> = hype_by_id
        .into_iter()
        .filter(|(id, _)| !direct_ids.contains(id))
        .collect();
    let new_memories = hype_only.len();
    let added_memories = new_memories.min(top_k.saturating_sub(direct.len()));
    hype_only.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.raw().cmp(&b.0.raw()))
    });
    for (id, score) in hype_only {
        direct.push(RankedItem {
            id: RankedItemId::Memory(id),
            rank: 0,
            score,
            snippet: None,
        });
    }
    direct.truncate(top_k);
    // Dense 1-based ranks in the new direct-first order.
    for (i, item) in direct.iter_mut().enumerate() {
        item.rank = (i as u32) + 1;
    }
    HypeUnionContribution {
        distinct_memories,
        new_memories,
        added_memories,
    }
}

/// Deploy-time gate for occupancy-scaled `ef_search`
/// (`[retrieval] ef_occupancy_scaling`). Default OFF — the planner's
/// configured ef is used verbatim. Sourced from the parsed config.
fn ef_occupancy_enabled() -> bool {
    brain_core::RetrievalTuning::active().ef_occupancy_scaling
}

/// Resolve the per-query `ef` for the memory probe.
///
/// Two inputs, answering different questions:
///
/// - `ef_factor` — *how many results are being asked for.* The floor is
///   `max(configured_ef, top_k * ef_factor)`. HNSW recall depends on the beam
///   being wider than the result set, and at the shipped defaults
///   `configured_ef` and `top_k` are both 64, so without this the beam equals
///   `k` exactly. Comes from the operator's `[hnsw] ef_factor`, read off the
///   index rather than re-declared here.
/// - occupancy scaling — *how large the haystack is.* Off by default
///   (`RetrievalTuning::ef_occupancy_scaling`). When on, ef rises toward live
///   occupancy so a small index is searched exhaustively (exact recall at tiny
///   N, no phantom neighbours), never below `top_k`, and capped at
///   `SEMANTIC_EF_SEARCH_MAX` so a huge index pays a bounded cost.
///
/// This function owns the whole decision. `HnswIndex::resolve_ef` applies
/// `ef_factor` only when `ef` is `None`, and this caller always passes
/// `Some(..)`, so the operator's `ef_factor` reaches the probe only here.
///
/// `ef_factor` defaults to 1, making the floor `max(configured_ef, top_k)`.
fn resolve_probe_ef(
    configured_ef: usize,
    top_k: usize,
    occupancy: usize,
    ef_factor: usize,
) -> usize {
    let floor = configured_ef.max(top_k.saturating_mul(ef_factor));
    if !ef_occupancy_enabled() {
        return floor.min(SEMANTIC_EF_SEARCH_MAX);
    }
    occupancy
        .min(SEMANTIC_EF_SEARCH_MAX)
        .max(floor)
        .max(top_k)
        .min(SEMANTIC_EF_SEARCH_MAX)
}

/// Union question-bridge statement hits into the direct statement-cosine
/// hits, recall-additively and non-displacingly — the statement analogue of
/// [`merge_memory_hits`]. Direct hits keep their head positions (so a
/// statement found by direct cosine is never demoted by a bridge-only hit);
/// statements found only via the question bridge are appended after, in
/// bridge-score order. A collision lifts the direct hit's score to the
/// stronger of the two. Filters bridge hits below `threshold`.
fn merge_statement_hits(
    direct: &mut Vec<RankedItem>,
    bridge: Vec<(brain_core::StatementId, f32)>,
    threshold: f32,
    top_k: usize,
) {
    use brain_core::StatementId;
    let mut bridge_by_id: HashMap<StatementId, f32> = HashMap::new();
    for (id, score) in bridge {
        if score < threshold {
            continue;
        }
        bridge_by_id
            .entry(id)
            .and_modify(|cur| {
                if score > *cur {
                    *cur = score;
                }
            })
            .or_insert(score);
    }
    if bridge_by_id.is_empty() {
        direct.truncate(top_k);
        return;
    }
    let mut direct_ids: HashSet<StatementId> = HashSet::new();
    for item in direct.iter_mut() {
        if let RankedItemId::Statement(s) = item.id {
            direct_ids.insert(s);
            if let Some(bs) = bridge_by_id.get(&s) {
                if *bs > item.score {
                    item.score = *bs;
                }
            }
        }
    }
    let mut bridge_only: Vec<(StatementId, f32)> = bridge_by_id
        .into_iter()
        .filter(|(id, _)| !direct_ids.contains(id))
        .collect();
    bridge_only.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.to_bytes().cmp(&b.0.to_bytes()))
    });
    for (id, score) in bridge_only {
        direct.push(RankedItem {
            id: RankedItemId::Statement(id),
            rank: 0,
            score,
            snippet: None,
        });
    }
    direct.truncate(top_k);
    for (i, item) in direct.iter_mut().enumerate() {
        item.rank = (i as u32) + 1;
    }
}

/// Lexicographic successor of `prefix`: the smallest byte string strictly
/// greater than every string starting with `prefix`. `None` when `prefix`
/// is all `0xFF` (unbounded above). Bounds the space-prefix timeline scan
/// without a trailing sentinel.
fn prefix_successor(prefix: &[u8]) -> Option<Vec<u8>> {
    let mut out = prefix.to_vec();
    while let Some(last) = out.last_mut() {
        if *last != 0xFF {
            *last += 1;
            return Some(out);
        }
        out.pop();
    }
    None
}

/// Cosine similarity between the query (with precomputed norm `a_norm`)
/// and candidate `b`, SIMD-accelerated over 8-wide lanes. Returns 0.0 when
/// either vector has zero magnitude (degenerate — never a real match).
pub(crate) fn cosine_prenorm(a: &[f32; VECTOR_DIM], a_norm: f32, b: &[f32; VECTOR_DIM]) -> f32 {
    use wide::f32x8;
    let score_started =
        FRAME_SCORE_NANOS.with(|nanos| nanos.get().map(|_| std::time::Instant::now()));
    let mut dot = f32x8::ZERO;
    let mut bsq = f32x8::ZERO;
    for (ca, cb) in a.as_chunks::<8>().0.iter().zip(b.as_chunks::<8>().0.iter()) {
        let va = f32x8::from([ca[0], ca[1], ca[2], ca[3], ca[4], ca[5], ca[6], ca[7]]);
        let vb = f32x8::from([cb[0], cb[1], cb[2], cb[3], cb[4], cb[5], cb[6], cb[7]]);
        dot += va * vb;
        bsq += vb * vb;
    }
    let b_norm = bsq.reduce_add().sqrt();
    let denom = a_norm * b_norm;
    let score = if denom <= f32::EPSILON {
        0.0
    } else {
        dot.reduce_add() / denom
    };
    if let Some(started) = score_started {
        let elapsed = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
        FRAME_SCORE_NANOS.with(|nanos| {
            nanos.set(nanos.get().map(|total| total.saturating_add(elapsed)));
        });
    }
    score
}

fn memory_kind_to_u8(kind: brain_core::MemoryKind) -> u8 {
    // Mirror brain-metadata::tables::memory::memory_kind_to_u8
    // (which is `pub(crate)` so we duplicate the 3-arm match
    // here rather than expose it crate-wide).
    match kind {
        brain_core::MemoryKind::Episodic => 0,
        brain_core::MemoryKind::Semantic => 1,
        brain_core::MemoryKind::Consolidated => 2,
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod hype_union_stage_cost_tests {
    use super::{merge_memory_hits, HypeUnionContribution, MemoryId, RankedItem, RankedItemId};

    #[must_use]
    fn direct_memory(id: MemoryId, score: f32) -> RankedItem {
        RankedItem {
            id: RankedItemId::Memory(id),
            rank: 1,
            score,
            snippet: None,
        }
    }

    #[test]
    fn counts_distinct_novel_and_retained_memories_after_reduction() {
        let shared = MemoryId::from_raw(1);
        let stronger = MemoryId::from_raw(2);
        let weaker = MemoryId::from_raw(3);
        let mut direct = vec![direct_memory(shared, 0.5)];
        let contribution = merge_memory_hits(
            &mut direct,
            vec![
                (shared, 0.75),
                (stronger, 0.6),
                (stronger, 0.9),
                (weaker, 0.8),
            ],
            2,
        );

        assert_eq!(
            contribution,
            HypeUnionContribution {
                distinct_memories: 3,
                new_memories: 2,
                added_memories: 1,
            },
        );
        assert_eq!(direct.len(), 2);
        assert_eq!(direct[0].id, RankedItemId::Memory(shared));
        assert_eq!(direct[0].score, 0.75);
        assert_eq!(direct[0].rank, 1);
        assert_eq!(direct[1].id, RankedItemId::Memory(stronger));
        assert_eq!(direct[1].score, 0.9);
        assert_eq!(direct[1].rank, 2);
        assert!(direct
            .iter()
            .all(|hit| hit.id != RankedItemId::Memory(weaker)));
    }

    #[test]
    fn full_direct_head_refuses_novel_memories_but_lifts_shared_scores() {
        let shared = MemoryId::from_raw(1);
        let novel = MemoryId::from_raw(2);
        let mut direct = vec![direct_memory(shared, 0.5)];
        let contribution = merge_memory_hits(&mut direct, vec![(shared, 0.75), (novel, 0.9)], 1);

        assert_eq!(
            contribution,
            HypeUnionContribution {
                distinct_memories: 2,
                new_memories: 1,
                added_memories: 0,
            },
        );
        assert_eq!(direct.len(), 1);
        assert_eq!(direct[0].id, RankedItemId::Memory(shared));
        assert_eq!(direct[0].score, 0.75);
    }

    #[test]
    fn shared_memories_have_no_novel_contribution_and_are_never_demoted() {
        let shared = MemoryId::from_raw(1);
        let mut direct = vec![direct_memory(shared, 0.9)];
        let contribution = merge_memory_hits(&mut direct, vec![(shared, 0.5)], 2);

        assert_eq!(
            contribution,
            HypeUnionContribution {
                distinct_memories: 1,
                new_memories: 0,
                added_memories: 0,
            },
        );
        assert_eq!(direct.len(), 1);
        assert_eq!(direct[0].id, RankedItemId::Memory(shared));
        assert_eq!(direct[0].score, 0.9);
    }

    #[test]
    fn zero_budget_refuses_every_memory_without_underflow() {
        let mut direct = vec![direct_memory(MemoryId::from_raw(1), 0.5)];
        let contribution = merge_memory_hits(&mut direct, vec![(MemoryId::from_raw(2), 0.9)], 0);

        assert_eq!(
            contribution,
            HypeUnionContribution {
                distinct_memories: 1,
                new_memories: 1,
                added_memories: 0,
            },
        );
        assert!(direct.is_empty());
    }

    #[test]
    fn empty_hype_reports_no_contribution_and_preserves_the_direct_cut() {
        let mut direct = vec![direct_memory(MemoryId::from_raw(1), 0.5)];
        let contribution = merge_memory_hits(&mut direct, Vec::new(), 0);

        assert_eq!(contribution, HypeUnionContribution::default());
        assert!(direct.is_empty());
        assert_eq!(
            merge_memory_hits(&mut direct, Vec::new(), 2),
            HypeUnionContribution::default(),
        );
        assert!(direct.is_empty());
    }
}
