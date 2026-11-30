//! Production `SemanticRetriever` impl.
//!
//! The trait + value types live in `brain-index::semantic_retriever`
//! (kept free of `brain-metadata` so brain-index stays
//! native-buildable on macOS). The impl ties together:
//!
//! - `brain-embed::Dispatcher` — for the `SemanticQuery::Text` path.
//! - per-space memory graphs, built from a space's own rows for spaces above
//!   the brute-force tier; smaller spaces are scanned exactly.
//! - each space's vector pools (`brain_planner::executor::pools`): HyPE
//!   questions unioned into the memory lane, statement embeddings and
//!   statement question-bridge questions for the statement lane. A pool
//!   holds one space's points, so a read searches only the spaces it covers.
//! - `brain-planner`'s `NamespaceStores` — for HNSW filter push-down over
//!   `MemoryMetadata` rows. Every row this retriever reads belongs to one
//!   namespace and lives in that namespace's own database, so each read
//!   resolves its store from the namespace the call already carries: a
//!   filter's `namespace_id`, a per-space graph's key, or a `MemoryId`'s own
//!   namespace field. A retriever bound to the shard store reads a file no
//!   tenant write ever touched, which returns nothing and reports nothing.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use brain_core::MemoryId;
use brain_embed::Dispatcher;
use brain_index::space_graph::{AdjacencyGraph, ResidentVectors, SpaceGraphFileError};
use brain_index::{
    ensure_embedder_match, project_memory_hits, project_statement_hits, validate_semantic_filters,
    HnswIndex, IndexParams, RankedItem, RankedItemId, SemanticError, SemanticFilters,
    SemanticQuery, SemanticRetriever, SemanticRetrieverConfig, SemanticScope, SpaceVectorSource,
    SEMANTIC_EF_SEARCH_MAX, VECTOR_DIM,
};
use brain_metadata::tables::memory::{
    space_timeline_prefix_space, MemoryMetadata, MEMORIES_BY_SPACE_TIMELINE_TABLE, MEMORIES_TABLE,
    SPACE_TIMELINE_KEY_LEN,
};
use brain_metadata::tables::statement::STATEMENTS_TABLE;
use brain_planner::executor::context::{NamespaceStores, SharedMetadataDb};
use brain_planner::executor::pools::{self, Lane};
use futures_lite::future::block_on;
use parking_lot::RwLock;
use redb::ReadableTable;

/// The brute-force tier: a space's live memory count at or below which its
/// memory lane is an exact cosine scan of its own stored vectors (the by-id
/// `MEMORY_VECTORS_TABLE` rows; recall = 1.0). Above it the space is served
/// by its own graph ([`BrainSemanticRetriever::per_space_memory`]) once that
/// graph covers it, and by the exact scan until then.
///
/// Not the latency crossover, deliberately. Measured
/// (`spec/19_benchmarks/07_space_layout.md`, `point_pool::tests::crossover`):
/// a space's graph ties the exact scan at ~500 vectors and wins on latency
/// from ~1,000. 20,000 is kept because a graph is not free: it is RAM charged
/// to the namespace's resident budget (more evictions), warm-pass build work,
/// and approximate where the exact scan returns recall 1.0. The price is
/// latency at the top of the tier: an exact scan of 20,000 vectors measured
/// ~9 ms p50. Lower it toward the crossover only where per-space RAM is cheap.
pub const SPACE_BRUTEFORCE_MAX: u64 = 20_000;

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
/// warm pass to absorb each write would spend its writing life on the exact scan
/// path. So a query folds up to this many outstanding rows and answers from
/// its own graph; a space with more outstanding than this is handed to the
/// warm pass and served by the exact scan until it is covered.
const SPACE_GRAPH_CATCHUP_MAX: usize = 4;

/// Resident bytes one space's graph may hold. A node costs one
/// full-precision vector plus its edge lists; the budget is divided by that
/// to get the node ceiling, so it holds whatever `VECTOR_DIM` is in force.
/// How many spaces hold a graph at once is the residency manager's call,
/// per namespace (§8c) — never a shard-wide recency race between tenants.
const SPACE_HNSW_BUDGET_BYTES: usize = 512 * 1024 * 1024;

/// Bytes one graph node occupies: the full-precision vector it stores plus
/// its edge lists, at the shipped `m` of 16. The edge allowance is rounded up,
/// so the derived ceiling is reached before the budget is spent rather than
/// after.
const SPACE_HNSW_BYTES_PER_NODE: usize = VECTOR_DIM * 4 + 1024;

/// Nodes one space's graph may hold. A space whose row count alone exceeds
/// this is scanned exactly.
const fn space_hnsw_max_nodes() -> usize {
    SPACE_HNSW_BUDGET_BYTES / SPACE_HNSW_BYTES_PER_NODE
}

/// Writes a built graph absorbs as exactly-scored delta before the warm pass
/// rebuilds it: the larger of this and a quarter of the graph.
const SPACE_GRAPH_DELTA_FLOOR: usize = 2048;

/// Share of a persisted graph's nodes that must still have a readable vector
/// for the file to be served; below it the space is rebuilt from rows. A
/// node loses its vector when its row is hard-forgotten or its subject is
/// erased, and a graph missing many is a graph whose routes run through holes.
const SPACE_GRAPH_MIN_PRESENT: f32 = 0.9;

/// A built graph a query may search: the structure (persisted as
/// `graph.hnsw`, ids and adjacency only), the space's resident view of the
/// vectors it routes over, and the rows written since it was captured.
struct Served {
    graph: AdjacencyGraph,
    vectors: ResidentVectors,
    /// Rows the graph does not hold, scored exactly beside it.
    delta: Vec<(MemoryId, Box<[f32; VECTOR_DIM]>)>,
    /// Every id in `graph` or `delta`: what the coverage proof checks.
    known: HashSet<MemoryId>,
}

impl Served {
    fn new(graph: AdjacencyGraph, vectors: ResidentVectors) -> Self {
        let known = graph.ids().iter().copied().collect();
        Self {
            graph,
            vectors,
            delta: Vec::new(),
            known,
        }
    }

    fn fold(&mut self, id: MemoryId, vector: [f32; VECTOR_DIM]) {
        if self.known.insert(id) {
            self.delta.push((id, Box::new(vector)));
        }
    }

    fn delta_limit(&self) -> usize {
        SPACE_GRAPH_DELTA_FLOOR.max(self.graph.len() / 4)
    }
}

/// One space's own graph, holding only that space's vectors.
///
/// Two halves, either or both present. `builder` is the RAM graph the warm
/// pass folds rows into — a first build, or a rebuild once the delta has
/// grown. `served` is what a query searches. A finished build is captured
/// into `served`, its structure written to `graph.hnsw`, and the builder
/// dropped, so a space holds one copy of its vectors once it is built.
struct SpaceGraph {
    builder: Option<HnswIndex>,
    served: Option<Served>,
    /// The space's registry row count when the entry was made: the builder's
    /// capacity hint.
    rows_hint: usize,
    /// Whether the warm pass has tried this space's `graph.hnsw` yet. Tried
    /// once per residency: a file that would not serve is rebuilt over.
    file_checked: bool,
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

impl SpaceGraph {
    /// Nodes resident for this space, across both halves.
    fn nodes(&self) -> usize {
        self.builder.as_ref().map_or(0, HnswIndex::len)
            + self
                .served
                .as_ref()
                .map_or(0, |s| s.graph.len() + s.delta.len())
    }

    /// Whether the structure the warm pass is filling already holds `id`.
    fn warm_holds(&self, id: MemoryId) -> bool {
        match (&self.builder, &self.served) {
            (Some(builder), _) => builder.contains(id),
            (None, Some(served)) => served.known.contains(&id),
            (None, None) => false,
        }
    }
}

/// One exact-tier space's resident view: its vectors decrypted once into
/// anonymous memory, so an exact scan scores them without opening a sealed
/// row per read. Filled by activation and by reads, pruned to the rows the
/// space still lists, and dropped with the space's graph on eviction or
/// erasure phase 2.
#[derive(Default)]
struct ExactView {
    /// Each memory's decrypted vector, or `None` for a stored vector that
    /// will not open — an erased subject's — so it is not retried per read.
    vectors: HashMap<MemoryId, Option<Box<[f32; VECTOR_DIM]>>>,
}

/// The per-space graphs resident on this shard, keyed by
/// `(namespace_id, space_id)`. Derived state: an entry may be dropped at any
/// time and the space's next query rebuilds it.
struct SpaceGraphCache {
    graphs: HashMap<(u32, [u8; 16]), SpaceGraph>,
    /// The resident views of Active spaces in the exact tier (§14: "the cost
    /// goes to activation, not to reads"). A space above the tier holds no
    /// view here: its graph's [`ResidentVectors`] is its one resident copy.
    views: HashMap<(u32, [u8; 16]), ExactView>,
    /// Monotonic query ordinal stamped into `last_used`.
    clock: u64,
}

impl SpaceGraphCache {
    fn new() -> Self {
        Self {
            graphs: HashMap::new(),
            views: HashMap::new(),
            clock: 0,
        }
    }

    /// Borrow a space's graph entry, making an empty one when the space has
    /// none. Returns `None` when `rows` exceeds the resident node ceiling —
    /// such a space is scanned exactly.
    fn entry(&mut self, key: (u32, [u8; 16]), rows: usize) -> Option<&mut SpaceGraph> {
        self.clock = self.clock.saturating_add(1);
        let clock = self.clock;
        let graph = match self.graphs.entry(key) {
            std::collections::hash_map::Entry::Occupied(found) => found.into_mut(),
            std::collections::hash_map::Entry::Vacant(slot) => {
                if rows > space_hnsw_max_nodes() {
                    return None;
                }
                slot.insert(SpaceGraph {
                    builder: None,
                    served: None,
                    rows_hint: rows,
                    file_checked: false,
                    last_used: clock,
                    warm_cursor: None,
                    warm_complete: false,
                })
            }
        };
        graph.last_used = clock;
        Some(graph)
    }

    /// The resident graphs that still have rows to fold, most recently
    /// queried first — so the warm pass serves the tenant somebody is
    /// querying before one that has gone quiet. A space holds a graph only
    /// because a query asked for it, and an eviction (§8c) drops it with
    /// its warming, so this is bounded by the spaces resident.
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
    /// Geometry and search knobs every per-space graph is built with.
    graph_params: IndexParams,
}

impl BrainSemanticRetriever {
    #[must_use]
    pub fn new(embedder: Arc<dyn Dispatcher>, stores: NamespaceStores) -> Self {
        Self {
            embedder,
            stores,
            active_model_fp: None,
            space_graphs: Arc::new(RwLock::new(SpaceGraphCache::new())),
            graph_params: IndexParams::default_v1(),
        }
    }

    /// The database holding `namespace`'s rows.
    ///
    /// Resolution is fallible and never falls back: a namespace whose store
    /// cannot be opened yields an error rather than another namespace's
    /// store, so no read can answer out of a tenant it was not scoped to.
    fn namespace_store(&self, namespace: u32) -> Result<SharedMetadataDb, SemanticError> {
        self.stores
            .namespace(brain_core::NamespaceId::from(namespace))
            .map_err(|e| {
                SemanticError::Internal(format!("namespace store {namespace} unopenable: {e}"))
            })
    }

    /// The store holding one space's rows. Never another space's: a store
    /// that will not open is an error, not a fallback.
    fn space_store(
        &self,
        namespace: u32,
        space: [u8; 16],
    ) -> Result<SharedMetadataDb, SemanticError> {
        self.stores
            .space(brain_core::NamespaceId::from(namespace), space)
            .map_err(|e| {
                SemanticError::Internal(format!("space store in namespace {namespace}: {e}"))
            })
    }

    /// The stores a read under `filters` covers: the filtered spaces, or every
    /// space of the namespace when none is set.
    fn scope_stores(
        &self,
        filters: &SemanticFilters,
    ) -> Result<Vec<SharedMetadataDb>, SemanticError> {
        let spaces: Vec<[u8; 16]> = filters.space_ids.iter().map(|a| (*a).into()).collect();
        self.stores
            .scope_stores(brain_core::NamespaceId::from(filters.namespace_id), &spaces)
            .map_err(|e| {
                SemanticError::Internal(format!(
                    "space stores in namespace {}: {e}",
                    filters.namespace_id
                ))
            })
    }

    #[cfg(test)]
    fn space_view_len(&self, namespace_id: u32, space_bytes: [u8; 16]) -> Option<usize> {
        self.space_graphs
            .read()
            .views
            .get(&(namespace_id, space_bytes))
            .map(|view| view.vectors.len())
    }

    /// Decrypt every vector `space` lists that its resident view does not
    /// hold yet: the bulk decrypt an activation pays so reads do not.
    fn fill_view(&self, namespace_id: u32, space_bytes: [u8; 16]) -> Result<(), SemanticError> {
        let store = self.space_store(namespace_id, space_bytes)?;
        let rtxn = store
            .read_txn()
            .map_err(|e| SemanticError::Internal(format!("read_txn: {e}")))?;
        let memories_t = rtxn
            .open_table(MEMORIES_TABLE)
            .map_err(|e| SemanticError::Internal(format!("open MEMORIES_TABLE: {e}")))?;
        let vectors = brain_metadata::VectorReader::open(
            &rtxn,
            store.subject_keys(),
            brain_metadata::RowScope::from_bytes(namespace_id, space_bytes),
        )
        .map_err(|e| SemanticError::Internal(format!("open vector reader: {e}")))?;
        let mut cache = self.space_graphs.write();
        let view = cache.views.entry((namespace_id, space_bytes)).or_default();
        for entry in memories_t
            .iter()
            .map_err(|e| SemanticError::Internal(format!("memory scan: {e}")))?
        {
            let (key, _) =
                entry.map_err(|e| SemanticError::Internal(format!("memory row read: {e}")))?;
            let id = MemoryId::from_raw(u128::from_be_bytes(key.value()));
            if view.vectors.contains_key(&id) {
                continue;
            }
            match read_vector(&vectors, id) {
                Ok(Some(v)) => {
                    view.vectors.insert(id, Some(Box::new(v)));
                }
                Ok(None) => {}
                Err(_) => {
                    view.vectors.insert(id, None);
                }
            }
        }
        Ok(())
    }

    #[cfg(test)]
    fn space_graph_nodes(&self, namespace_id: u32, space_bytes: [u8; 16]) -> Option<usize> {
        self.space_graphs
            .read()
            .graphs
            .get(&(namespace_id, space_bytes))
            .map(SpaceGraph::nodes)
    }

    /// Build every per-space graph with `params` (the shard's `[hnsw]`
    /// section) instead of the shipped defaults.
    #[must_use]
    pub fn with_index_params(mut self, params: IndexParams) -> Self {
        self.graph_params = params;
        self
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

    /// The memory lane: one probe per space the read covers, merged by score.
    ///
    /// Every space is searched on its own (§5): a space at or below
    /// [`SPACE_BRUTEFORCE_MAX`] by an exact scan of its own rows, a larger one
    /// by its own graph once that graph covers it, and by the exact scan until
    /// then. No probe walks a structure holding another space's vectors, so
    /// no tenant's corpus shapes another tenant's answer. Scores are cosines
    /// under one embedding model, so merging them across spaces of one lane
    /// is a merge of one quantity; fusion across lanes stays rank-based.
    fn search_memory(
        &self,
        vector: &[f32; VECTOR_DIM],
        config: &SemanticRetrieverConfig,
        filters: &SemanticFilters,
    ) -> Result<Vec<RankedItem>, SemanticError> {
        let namespace_id = filters.namespace_id;
        let spaces: Vec<[u8; 16]> = if filters.space_ids.is_empty() {
            self.namespace_store(namespace_id)?
                .space_ordinals(namespace_id)
                .map_err(|e| SemanticError::Internal(format!("space ordinals: {e}")))?
                .into_iter()
                .map(|(space, _)| space)
                .collect()
        } else {
            filters.space_ids.iter().map(|a| (*a).into()).collect()
        };
        let mut hits: Vec<(MemoryId, f32)> = Vec::new();
        for &space in &spaces {
            let Some((rows, active)) = self.space_row_count(namespace_id, space)? else {
                continue;
            };
            // A read that admits forgotten memories is served exactly: a
            // space's graph is folded from its live timeline and cannot
            // promise to hold a memory forgotten before it was folded. A
            // space that is not Active is served exactly too: a graph is RAM
            // the residency manager charges at activation, and a
            // namespace-wide read touching a cold space must not make it
            // resident (§8c).
            let graph_hits = if active && rows > SPACE_BRUTEFORCE_MAX && !filters.include_tombstoned
            {
                self.per_space_memory(vector, config, filters, space, rows)?
            } else {
                None
            };
            match graph_hits {
                Some(found) => hits.extend(found),
                None => hits.extend(self.brute_force_memory(
                    vector,
                    config,
                    filters,
                    space,
                    active && rows <= SPACE_BRUTEFORCE_MAX,
                )?),
            }
        }
        hits.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.raw().cmp(&b.0.raw()))
        });
        hits.truncate(config.top_k);
        let mut direct = project_memory_hits(hits, config.similarity_threshold);
        let hype_rows = self.stores.memory_tables(MEMORIES_TABLE);
        self.apply_hype_union(&mut direct, vector, config, filters, &spaces, &hype_rows);
        Ok(direct)
    }

    /// The space's live memory count from the SPACES registry — the routing
    /// input that decides between an exact scan, the space's own graph, and
    /// the exact scan. `None` when the space has no registry row.
    ///
    /// The registry row is the namespace's own, so it is read from the
    /// namespace's own store. Read from the shard store it is always absent,
    /// which routes every single-space query into an exact scan of a store
    /// that holds no rows at all.
    fn space_row_count(
        &self,
        namespace_id: u32,
        space_bytes: [u8; 16],
    ) -> Result<Option<(u64, bool)>, SemanticError> {
        let store = self.namespace_store(namespace_id)?;
        let rtxn = store
            .read_txn()
            .map_err(|e| SemanticError::Internal(format!("read_txn: {e}")))?;
        let count = brain_metadata::space_get(&rtxn, namespace_id, space_bytes)
            .map_err(|e| SemanticError::Internal(format!("space_get: {e}")))?
            .map(|meta| {
                (
                    meta.memory_count,
                    meta.activity == brain_metadata::tables::space::SpaceActivity::Active,
                )
            });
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
    /// every id it lists. Nothing here assumes timeline keys only ever grow,
    /// so a backdated write, a clock step, or a restored row re-inserted at
    /// its original time leaves the graph uncovered like any other missing
    /// row. A memory forgotten after it was folded keeps its node and is
    /// dropped from results by the metadata predicate.
    ///
    /// **No query builds the graph.** A query folds at most
    /// [`SPACE_GRAPH_CATCHUP_MAX`] outstanding rows, and only to absorb the
    /// writes that landed since the graph last covered the space. A space with
    /// more outstanding than that is handed to
    /// [`BrainSemanticRetriever::warm_space_graphs`] and served by the exact scan
    /// path meanwhile, so construction never lands on the request lane.
    ///
    /// `rows` is the space's registry write count, which only ever grows, so
    /// it bounds the graph from above and never under-states what the budget
    /// must hold.
    ///
    /// Returns `Ok(None)` — the caller scans the space exactly —
    /// when the space is too large to hold a resident graph, or when the graph
    /// still needs a build to hold every row the space's timeline lists.
    fn per_space_memory(
        &self,
        vector: &[f32; VECTOR_DIM],
        config: &SemanticRetrieverConfig,
        filters: &SemanticFilters,
        space_bytes: [u8; 16],
        rows: u64,
    ) -> Result<Option<Vec<(MemoryId, f32)>>, SemanticError> {
        let namespace_id = filters.namespace_id;
        let store = self.space_store(namespace_id, space_bytes)?;
        let rtxn = store
            .read_txn()
            .map_err(|e| SemanticError::Internal(format!("read_txn: {e}")))?;
        let mut cache = self.space_graphs.write();
        let Some(graph) = cache.entry(
            (namespace_id, space_bytes),
            usize::try_from(rows).unwrap_or(usize::MAX),
        ) else {
            tracing::debug!(
                target: "brain_ops::semantic_retriever",
                namespace_id,
                rows,
                "per-space graph declined: space exceeds the resident node budget",
            );
            return Ok(None);
        };
        let Some(served) = graph.served.as_mut() else {
            // Nothing built or loaded yet: the warm pass does that, never a
            // query.
            graph.warm_complete = false;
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
        let mut outstanding: Vec<MemoryId> = Vec::with_capacity(SPACE_GRAPH_CATCHUP_MAX + 1);
        let mut needs_warm = false;
        for entry in range {
            let (key, _) =
                entry.map_err(|e| SemanticError::Internal(format!("timeline entry: {e}")))?;
            let key = key.value();
            if key.len() != SPACE_TIMELINE_KEY_LEN {
                continue;
            }
            let id = MemoryId::from_raw(u128::from_be_bytes(key[36..52].try_into().unwrap()));
            if served.known.contains(&id) {
                continue;
            }
            if outstanding.len() == SPACE_GRAPH_CATCHUP_MAX {
                needs_warm = true;
                break;
            }
            outstanding.push(id);
        }

        // Catch-up: absorb the writes that landed since the graph last
        // covered the space, as exactly-scored delta.
        if !needs_warm && !outstanding.is_empty() {
            // One reader for the whole list: `get_artifact_vector` would open
            // three redb tables per candidate.
            let vectors = brain_metadata::VectorReader::open(
                &rtxn,
                store.subject_keys(),
                brain_metadata::RowScope::from_bytes(namespace_id, space_bytes),
            )
            .map_err(|e| SemanticError::Internal(format!("open vector reader: {e}")))?;
            for id in &outstanding {
                match read_vector(&vectors, *id) {
                    Ok(Some(v)) => served.fold(*id, v),
                    // No stored vector yet: the warm pass picks the row up
                    // once it lands.
                    Ok(None) => {
                        needs_warm = true;
                        break;
                    }
                    // A vector that WILL NOT OPEN is an erased subject's
                    // embedding. It is counted as covered — it can never be
                    // scored — rather than retried on every query.
                    Err(e) => {
                        tracing::warn!(
                            target: "brain_ops::semantic_retriever",
                            namespace_id,
                            memory_id = id.raw(),
                            error = %e,
                            "per-space graph catch-up: stored vector did not open; this row \
                             stays out of the graph",
                        );
                        served.known.insert(*id);
                    }
                }
            }
        }

        if needs_warm {
            // Hand the space to the warm pass. With no rebuild running, it
            // rescans from the start: an outstanding row may sit behind the
            // cursor, which is what a backdated or restored row looks like.
            if graph.builder.is_none() {
                graph.warm_cursor = None;
            }
            graph.warm_complete = false;
            tracing::debug!(
                target: "brain_ops::semantic_retriever",
                namespace_id,
                rows,
                "per-space graph catch-up pending: rows left to fold",
            );
            return Ok(None);
        }

        let memories = rtxn
            .open_table(MEMORIES_TABLE)
            .map_err(|e| SemanticError::Internal(format!("open MEMORIES_TABLE: {e}")))?;
        let space_filter: HashSet<[u8; 16]> = HashSet::from([space_bytes]);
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
                // Only a live-only read reaches a graph; see `search_memory`.
                false,
            )
        };
        let ef = resolve_probe_ef(
            config.ef_search,
            config.top_k,
            served.graph.len(),
            self.graph_params.ef_factor,
        );
        let mut hits = served
            .graph
            .search(&served.vectors, vector, config.top_k, ef, id_passes);
        let query_norm = l2_norm(vector);
        for (id, v) in &served.delta {
            if id_passes(*id) {
                hits.push((*id, cosine_prenorm(vector, query_norm, v)));
            }
        }
        hits.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.raw().cmp(&b.0.raw())));
        hits.truncate(config.top_k);
        Ok(Some(hits))
    }

    /// A space's persisted graph, made servable: its structure read from
    /// `graph.hnsw` and its resident view decrypted from the space's rows into
    /// anonymous memory. `None` — build from rows instead — when there is no
    /// file, the file is damaged, or too many of its nodes have lost their
    /// vector to route through.
    fn load_persisted(
        &self,
        namespace_id: u32,
        space_bytes: [u8; 16],
        vectors: &brain_metadata::VectorReader<'_>,
    ) -> Option<Served> {
        let path = self
            .stores
            .space_paths(brain_core::NamespaceId::from(namespace_id), space_bytes)
            .ok()?
            .graph_hnsw();
        let graph = match AdjacencyGraph::read(&path) {
            Ok(graph) => graph,
            Err(SpaceGraphFileError::Io(e)) if e.kind() == std::io::ErrorKind::NotFound => {
                return None;
            }
            Err(e) => {
                tracing::warn!(
                    target: "brain_ops::semantic_retriever",
                    namespace_id,
                    error = %e,
                    "graph.hnsw unusable; rebuilding the space's graph from rows",
                );
                return None;
            }
        };
        let resident = ResidentVectors::build(&graph, |id| read_vector(vectors, id).ok().flatten());
        #[allow(clippy::cast_precision_loss)]
        if (resident.present() as f32) < SPACE_GRAPH_MIN_PRESENT * graph.len() as f32 {
            tracing::debug!(
                target: "brain_ops::semantic_retriever",
                namespace_id,
                nodes = graph.len(),
                present = resident.present(),
                "graph.hnsw routes through too many lost vectors; rebuilding",
            );
            return None;
        }
        Some(Served::new(graph, resident))
    }

    /// Write a built graph's structure to the space's `graph.hnsw`. The file
    /// is derived, so a failure is logged and the graph keeps serving from
    /// RAM; the next activation rebuilds it from rows.
    fn persist(&self, namespace_id: u32, space_bytes: [u8; 16], graph: &AdjacencyGraph) {
        let written = self
            .stores
            .space_paths(brain_core::NamespaceId::from(namespace_id), space_bytes)
            .map_err(|e| e.to_string())
            .and_then(|paths| graph.write(&paths.graph_hnsw()).map_err(|e| e.to_string()));
        if let Err(e) = written {
            tracing::warn!(
                target: "brain_ops::semantic_retriever",
                namespace_id,
                error = %e,
                "graph.hnsw not written; the graph serves from RAM only",
            );
        }
    }

    /// Fold vectors into the per-space graphs a query asked for, and report
    /// how much work was done.
    ///
    /// This is where a space's own graph comes into being. A query never
    /// builds one — it marks the space and scans it exactly, so index
    /// construction costs a caller nothing. For each marked space, most
    /// recently queried first, the pass:
    ///
    /// 1. **activates** a space with nothing resident: reads its `graph.hnsw`
    ///    and decrypts the vectors it routes over, or, with no usable file,
    ///    starts a RAM builder;
    /// 2. **folds** timeline rows the graph does not hold — into the builder
    ///    while one runs, otherwise into the served graph's exact delta;
    /// 3. **captures** a finished builder: the structure is written to
    ///    `graph.hnsw` (ids and adjacency, no vectors), the graph starts
    ///    serving, and the builder is dropped;
    /// 4. **rebuilds** once the delta outgrows its limit, by starting a fresh
    ///    builder while the current graph keeps serving.
    ///
    /// It stops after `budget` units — one per vector folded, one per
    /// activation — so the shard's executor is handed back; a background
    /// driver calls it until it reports `0`. Nothing here decides whether a
    /// graph may answer a query: a query proves coverage against the space's
    /// whole timeline every time.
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
            let Ok(store) = self
                .stores
                .space(brain_core::NamespaceId::from(namespace_id), space_bytes)
            else {
                continue;
            };
            let Ok(rtxn) = store.read_txn() else {
                continue;
            };
            let Ok(timeline_t) = rtxn.open_table(MEMORIES_BY_SPACE_TIMELINE_TABLE) else {
                continue;
            };
            // One reader per space, not one per row folded.
            let Ok(vectors) = brain_metadata::VectorReader::open(
                &rtxn,
                store.subject_keys(),
                brain_metadata::RowScope::from_bytes(namespace_id, space_bytes),
            ) else {
                continue;
            };
            let Some(graph) = cache.graphs.get_mut(&(namespace_id, space_bytes)) else {
                continue;
            };

            // 1. Activation.
            if graph.served.is_none() && graph.builder.is_none() {
                if !graph.file_checked {
                    graph.file_checked = true;
                    if let Some(served) = self.load_persisted(namespace_id, space_bytes, &vectors) {
                        graph.served = Some(served);
                        graph.warm_cursor = None;
                        folded += 1;
                        continue;
                    }
                }
                let Ok(builder) = HnswIndex::with_capacity_hint(self.graph_params, graph.rows_hint)
                else {
                    continue;
                };
                graph.builder = Some(builder);
                graph.warm_cursor = None;
            }

            // 2. Fold.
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
                if graph.warm_holds(id) {
                    graph.warm_cursor = Some(key);
                    continue;
                }
                let v = match read_vector(&vectors, id) {
                    Ok(Some(v)) => v,
                    // The cursor stays behind this row so the next call
                    // reaches it again once its vector lands.
                    Ok(None) => {
                        exhausted = false;
                        break;
                    }
                    Err(e) => {
                        // A vector that will not open never will. The cursor
                        // advances past it, or the pass stalls on one erased
                        // subject's row for the life of the process.
                        tracing::warn!(
                            target: "brain_ops::semantic_retriever",
                            namespace_id,
                            memory_id = id.raw(),
                            error = %e,
                            "per-space graph warm: stored vector did not open; skipping this row",
                        );
                        if let (None, Some(served)) = (&graph.builder, graph.served.as_mut()) {
                            served.known.insert(id);
                        }
                        graph.warm_cursor = Some(key);
                        continue;
                    }
                };
                if let Some(builder) = graph.builder.as_mut() {
                    if builder.insert(id, &v).is_err() {
                        exhausted = false;
                        break;
                    }
                } else if let Some(served) = graph.served.as_mut() {
                    served.fold(id, v);
                }
                graph.warm_cursor = Some(key);
                folded += 1;
                if folded >= budget {
                    exhausted = false;
                    break;
                }
            }

            // 3. Capture.
            if exhausted {
                if let Some(builder) = graph.builder.take() {
                    let (structure, resident) = AdjacencyGraph::capture(&builder);
                    drop(builder);
                    let mut next = Served::new(structure, resident);
                    // Rows a query folded while the rebuild ran, behind its
                    // cursor, stay as delta.
                    if let Some(previous) = graph.served.take() {
                        for (id, v) in previous.delta {
                            next.fold(id, *v);
                        }
                    }
                    self.persist(namespace_id, space_bytes, &next.graph);
                    graph.served = Some(next);
                    // The builder only saw rows ahead of its cursor. One more
                    // sweep from the start folds any written behind it — a
                    // backdated or restored row — into the delta.
                    graph.warm_cursor = None;
                    continue;
                }
                graph.warm_complete = true;
                tracing::debug!(
                    target: "brain_ops::semantic_retriever",
                    namespace_id,
                    nodes = graph.nodes(),
                    "per-space graph warm: space covered",
                );
            }

            // 4. Rebuild once the delta outgrows the graph it sits beside.
            if graph.builder.is_none() {
                if let Some(served) = &graph.served {
                    if served.delta.len() > served.delta_limit() {
                        if let Ok(builder) = HnswIndex::with_capacity_hint(
                            self.graph_params,
                            served.graph.len() + served.delta.len(),
                        ) {
                            graph.builder = Some(builder);
                            graph.warm_cursor = None;
                            graph.warm_complete = false;
                        }
                    }
                }
            }
        }
        drop(cache);
        // The same pass builds the graphs of each open space's vector pools
        // that have grown past their exact tier.
        folded
            + pools::warm_pools(
                &self.stores,
                budget.saturating_sub(folded),
                self.graph_params,
            )
    }

    /// Exact-cosine scan of one space's own vectors.
    ///
    /// The space's store holds only that space's rows, so the scan walks its
    /// memory rows, keeps the ones clearing every filter, resolves each
    /// survivor's vector from the by-id vector rows and scores exact cosine.
    /// A vector that will not open is an erased subject's embedding: that
    /// candidate drops out, which is the erasure guarantee working.
    fn brute_force_memory(
        &self,
        vector: &[f32; VECTOR_DIM],
        config: &SemanticRetrieverConfig,
        filters: &SemanticFilters,
        space_bytes: [u8; 16],
        resident: bool,
    ) -> Result<Vec<(MemoryId, f32)>, SemanticError> {
        let namespace_id = filters.namespace_id;
        let store = self.space_store(namespace_id, space_bytes)?;
        let rtxn = store
            .read_txn()
            .map_err(|e| SemanticError::Internal(format!("read_txn: {e}")))?;
        let memories_t = rtxn
            .open_table(MEMORIES_TABLE)
            .map_err(|e| SemanticError::Internal(format!("open MEMORIES_TABLE: {e}")))?;
        // One reader for the whole scan, not three table opens per candidate.
        let vectors = brain_metadata::VectorReader::open(
            &rtxn,
            store.subject_keys(),
            brain_metadata::RowScope::from_bytes(namespace_id, space_bytes),
        )
        .map_err(|e| SemanticError::Internal(format!("open vector reader: {e}")))?;

        let space_filter: HashSet<[u8; 16]> = HashSet::from([space_bytes]);
        let kind_filter = filters.memory_kind.map(memory_kind_to_u8);
        let query_norm = l2_norm(vector);
        let mut hits: Vec<(MemoryId, f32)> = Vec::new();
        // An Active space reads its resident view and decrypts only the rows
        // the view does not hold yet; anything else (a cold space a broad
        // read touches) decrypts per read and builds nothing (§8c).
        let mut cache = resident.then(|| self.space_graphs.write());
        let mut view = cache
            .as_mut()
            .map(|cache| cache.views.entry((namespace_id, space_bytes)).or_default());
        let mut listed: HashSet<MemoryId> = HashSet::new();
        let rows = memories_t
            .iter()
            .map_err(|e| SemanticError::Internal(format!("memory scan: {e}")))?;
        for entry in rows {
            let (key, row) =
                entry.map_err(|e| SemanticError::Internal(format!("memory row read: {e}")))?;
            let id = MemoryId::from_raw(u128::from_be_bytes(key.value()));
            if view.is_some() {
                listed.insert(id);
            }
            if !memory_row_passes(
                &row.value(),
                namespace_id,
                &space_filter,
                kind_filter,
                filters.created_at_ms.as_ref(),
                &filters.session_ids,
                filters.include_tombstoned,
            ) {
                continue;
            }
            if let Some(Some(held)) = view.as_ref().and_then(|view| view.vectors.get(&id)) {
                let cos = cosine_prenorm(vector, query_norm, held);
                if cos >= config.similarity_threshold {
                    hits.push((id, cos));
                }
                continue;
            }
            if view
                .as_ref()
                .is_some_and(|view| view.vectors.contains_key(&id))
            {
                // Held as "will not open": an erased subject's vector.
                continue;
            }
            let v = match read_vector(&vectors, id) {
                Ok(Some(v)) => v,
                Ok(None) => continue,
                Err(e) => {
                    tracing::warn!(
                        target: "brain_ops::semantic_retriever",
                        namespace_id,
                        memory_id = id.raw(),
                        error = %e,
                        "space scan: stored vector did not open; candidate dropped",
                    );
                    if let Some(view) = view.as_mut() {
                        view.vectors.insert(id, None);
                    }
                    continue;
                }
            };
            if let Some(view) = view.as_mut() {
                view.vectors.insert(id, Some(Box::new(v)));
            }
            let cos = cosine_prenorm(vector, query_norm, &v);
            if cos >= config.similarity_threshold {
                hits.push((id, cos));
            }
        }
        // A row the space no longer lists (a hard forget) leaves the view.
        if let Some(view) = view {
            if view.vectors.len() > listed.len() {
                view.vectors.retain(|id, _| listed.contains(id));
            }
        }
        hits.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.raw().cmp(&b.0.raw()))
        });
        hits.truncate(config.top_k);
        Ok(hits)
    }

    /// Union HyPE question-vector hits into a memory lane's direct hits.
    /// Probes each covered space's HyPE pool with the same query vector,
    /// keeps only hits clearing the threshold and passing the same metadata
    /// filters the direct lane applied, and merges best-per-memory.
    /// Recall-additive: a direct hit is never dropped and never demoted.
    fn apply_hype_union(
        &self,
        direct: &mut Vec<RankedItem>,
        vector: &[f32; VECTOR_DIM],
        config: &SemanticRetrieverConfig,
        filters: &SemanticFilters,
        spaces: &[[u8; 16]],
        memories: &brain_planner::executor::context::MemoryTables<[u8; 16], MemoryMetadata>,
    ) {
        let namespace_id = filters.namespace_id;
        let mut raw: Vec<(MemoryId, f32)> = Vec::new();
        for &space in spaces {
            let Ok(store) = self.space_store(namespace_id, space) else {
                continue;
            };
            pools::with_pool(&store, Lane::Hype, |pool| {
                raw.extend(
                    pool.search(vector, config.top_k, config.ef_search, |_| true)
                        .into_iter()
                        .map(|(owner, _, score)| (pools::owner_memory(&owner), score)),
                );
            });
        }
        let space_filter: HashSet<[u8; 16]> =
            filters.space_ids.iter().map(|a| (*a).into()).collect();
        let kind_filter = filters.memory_kind.map(memory_kind_to_u8);
        let created_range = filters.created_at_ms.clone();
        let session_filter = filters.session_ids.clone();
        let filtered: Vec<(MemoryId, f32)> = raw
            .into_iter()
            .filter(|(id, score)| {
                *score >= config.similarity_threshold
                    && id.namespace().raw() == namespace_id
                    && memories
                        .for_memory(*id)
                        .and_then(|table| table.get(&id.raw().to_be_bytes()).ok().flatten())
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
                        .unwrap_or(false)
            })
            .collect();
        merge_memory_hits(direct, filtered, config.top_k);
    }

    /// The statement lane: each covered space's statement pool, with its
    /// question-bridge pool unioned in, every hit validated against its row.
    fn search_statement(
        &self,
        vector: &[f32; VECTOR_DIM],
        config: &SemanticRetrieverConfig,
        filters: &SemanticFilters,
    ) -> Result<Vec<RankedItem>, SemanticError> {
        // Over-fetch so the row filter (tombstone, session) can drop hits
        // without under-filling top-k.
        let fetch = config
            .top_k
            .saturating_mul(4)
            .clamp(config.top_k, SEMANTIC_EF_SEARCH_MAX);
        let ef = config.ef_search.max(fetch).min(SEMANTIC_EF_SEARCH_MAX);
        let stores = self.scope_stores(filters)?;
        // A statement's id names no space, so its row is looked for in each
        // store the read covers: the filtered spaces, or the whole namespace.
        let mut tables = Vec::new();
        for store in &stores {
            let rtxn = store
                .read_txn()
                .map_err(|e| SemanticError::Internal(format!("read_txn: {e}")))?;
            tables.push(
                rtxn.open_table(STATEMENTS_TABLE)
                    .map_err(|e| SemanticError::Internal(format!("open STATEMENTS_TABLE: {e}")))?,
            );
        }
        let space_filter: HashSet<[u8; 16]> =
            filters.space_ids.iter().map(|a| (*a).into()).collect();
        let session_filter = filters.session_ids.clone();
        let passes = |id: brain_core::StatementId| -> bool {
            let Some(row) = tables
                .iter()
                .find_map(|table| table.get(&id.to_bytes()).ok().flatten())
            else {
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
        let probe = |lane: Lane| -> Vec<(brain_core::StatementId, f32)> {
            let mut hits: Vec<(brain_core::StatementId, f32)> = Vec::new();
            for store in &stores {
                pools::with_pool(store, lane, |pool| {
                    hits.extend(
                        pool.search(vector, fetch, ef, |_| true)
                            .into_iter()
                            .map(|(owner, _, score)| (pools::owner_statement(&owner), score)),
                    );
                });
            }
            hits.retain(|(id, _)| passes(*id));
            hits.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            // A statement may answer through several bridge questions (one
            // group per slot); keep its best.
            let mut seen = HashSet::new();
            hits.retain(|(id, _)| seen.insert(*id));
            hits
        };

        let mut hits = probe(Lane::Statement);
        hits.truncate(config.top_k);
        let mut direct = project_statement_hits(hits, config.similarity_threshold);
        // Question-bridge union: a bridge-only statement (no direct cosine
        // hit) joins the lane — the phrasing-gap recall the bridge exists
        // for. The RECALL projector maps each `StatementId` back to its
        // evidence memory.
        merge_statement_hits(
            &mut direct,
            probe(Lane::StatementQuestion),
            config.similarity_threshold,
            config.top_k,
        );
        Ok(direct)
    }

    fn merge_and_rerank(
        &self,
        memory: Vec<RankedItem>,
        statement: Vec<RankedItem>,
        config: &SemanticRetrieverConfig,
    ) -> Vec<RankedItem> {
        let mut combined: Vec<RankedItem> = memory.into_iter().chain(statement).collect();
        combined.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        combined.truncate(config.top_k);
        for (i, item) in combined.iter_mut().enumerate() {
            item.rank = (i as u32) + 1;
        }
        combined
    }
}

impl SemanticRetriever for BrainSemanticRetriever {
    fn retrieve(
        &self,
        query: &SemanticQuery,
        scope: SemanticScope,
        config: &SemanticRetrieverConfig,
        _arena: Option<&dyn SpaceVectorSource>,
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
            SemanticScope::Memory => self.search_memory(&vector, config, &config.filters.0),
            SemanticScope::Statement => self.search_statement(&vector, config, &config.filters.0),
            SemanticScope::Both => {
                let memory = self.search_memory(&vector, config, &config.filters.0)?;
                let statement = self.search_statement(&vector, config, &config.filters.0)?;
                Ok(self.merge_and_rerank(memory, statement, config))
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

    fn release_space(&self, namespace_id: u32, space: [u8; 16]) {
        let mut cache = self.space_graphs.write();
        cache.graphs.remove(&(namespace_id, space));
        cache.views.remove(&(namespace_id, space));
    }

    fn activate_space(&self, namespace_id: u32, space: [u8; 16]) {
        let exact_tier = matches!(
            self.space_row_count(namespace_id, space),
            Ok(Some((rows, _))) if rows <= SPACE_BRUTEFORCE_MAX
        );
        if !exact_tier {
            return;
        }
        if let Err(e) = self.fill_view(namespace_id, space) {
            tracing::warn!(
                target: "brain_ops::semantic_retriever",
                namespace_id,
                error = %e,
                "activation: resident view not built; the first read builds it",
            );
        }
    }

    fn vector_for(
        &self,
        id: brain_core::MemoryId,
    ) -> Result<Option<[f32; VECTOR_DIM]>, SemanticError> {
        // The exact embedding was persisted by-id at ENCODE, so resolve it from
        // the artifact store first — a single point lookup, no model forward
        // pass — exactly as the brute-force lane does. This is called for each
        // entity-graph walk candidate (a small, capped set) to cue-condition it
        // by cosine to the query; re-embedding every one on the read hot path
        // burns the BGE model needlessly.
        //
        // A `MemoryId` carries its namespace in its top 32 bits (**I1**), so
        // the row is read from the store that owns it without the caller
        // having to pass a scope.
        let Ok(store) = self.stores.memory_store(id) else {
            return Ok(None);
        };
        let Ok(rtxn) = store.read_txn() else {
            return Ok(None);
        };
        match crate::memory_artifact::get_artifact_vector(
            &rtxn,
            store.subject_keys(),
            id.to_be_bytes(),
        ) {
            Ok(Some(v)) => return Ok(Some(v)),
            // No stored vector: fall through to the text, which is the
            // passage the index was built from.
            Ok(None) => {}
            // A stored vector that will not open. The text will not open
            // either — both are under the same key — so the fallback below
            // would only repeat the refusal. REFUSED to the caller, coarsely:
            // the cause is logged for an operator and the value carries no
            // reason, because a wrong key, a destroyed key and a tampered row
            // are one answer to anyone who is not the operator.
            Err(e) => {
                tracing::warn!(
                    target: "brain_ops::semantic_retriever",
                    ?id,
                    error = %e,
                    "stored vector did not open; refused to the caller rather than reported \
                     absent",
                );
                return Err(SemanticError::PayloadUnreadable);
            }
        }
        // Fallback — a fresh-this-run miss (the artifact row for a memory
        // encoded this process hasn't been point-persisted yet): reconstruct
        // from the stored text, the same passage the index was built from. A
        // missing memory row or a missing text row is an ABSENCE: nothing is
        // there to open.
        // The text is sealed under the memory's own subject's data key, and
        // the memory row supplies both the subject and the scope the payload
        // is bound to.
        let Ok(memories) = rtxn.open_table(brain_metadata::tables::memory::MEMORIES_TABLE) else {
            return Ok(None);
        };
        let Ok(Some(found)) = memories.get(&id.to_be_bytes()) else {
            return Ok(None);
        };
        let row = found.value();
        let Ok(texts) = brain_metadata::TextReader::open(
            &rtxn,
            store.subject_keys(),
            brain_metadata::RowScope::from_bytes(row.namespace_id, row.space_id_bytes),
        ) else {
            return Ok(None);
        };
        let text = match texts.get_string_of_row(&row) {
            Ok(Some(t)) => t,
            Ok(None) => return Ok(None),
            Err(e) => {
                tracing::warn!(
                    target: "brain_ops::semantic_retriever",
                    ?id,
                    error = %e,
                    "memory text did not open; refused to the caller rather than reported absent",
                );
                return Err(SemanticError::PayloadUnreadable);
            }
        };
        Ok(block_on(self.embedder.embed(&text)).ok())
    }
}

/// One memory's stored vector: `Ok(None)` when no vector is stored yet,
/// `Err` when one is stored and will not open (an erased subject's).
fn read_vector(
    vectors: &brain_metadata::VectorReader<'_>,
    id: MemoryId,
) -> Result<Option<[f32; VECTOR_DIM]>, String> {
    vectors
        .get(id)
        .map_err(|e| e.to_string())?
        .map(|b| crate::memory_artifact::decode_vector(&b).map_err(|e| e.to_string()))
        .transpose()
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
fn merge_memory_hits(direct: &mut Vec<RankedItem>, hype: Vec<(MemoryId, f32)>, top_k: usize) {
    if hype.is_empty() {
        direct.truncate(top_k);
        return;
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

/// L2 norm of a 1024-d vector, SIMD-accelerated over 8-wide lanes.
fn l2_norm(v: &[f32; VECTOR_DIM]) -> f32 {
    use wide::f32x8;
    let mut acc = f32x8::ZERO;
    // 1024 == 128 * 8, so the whole vector is covered by full lanes.
    for chunk in v.as_chunks::<8>().0.iter() {
        let x = f32x8::from([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]);
        acc += x * x;
    }
    acc.reduce_add().sqrt()
}

/// Cosine similarity between the query (with precomputed norm `a_norm`)
/// and candidate `b`, SIMD-accelerated over 8-wide lanes. Returns 0.0 when
/// either vector has zero magnitude (degenerate — never a real match).
fn cosine_prenorm(a: &[f32; VECTOR_DIM], a_norm: f32, b: &[f32; VECTOR_DIM]) -> f32 {
    use wide::f32x8;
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
    if denom <= f32::EPSILON {
        return 0.0;
    }
    // Rounding can land a parallel pair a hair outside [-1, 1]; a cosine is
    // reported as a bounded similarity, so it is clamped back.
    (dot.reduce_add() / denom).clamp(-1.0, 1.0)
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
