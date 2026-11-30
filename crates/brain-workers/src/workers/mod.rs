//! The concrete workers. Each is a peer module here; the crate root
//! re-exports the public surface.
//!
//! There are more modules here than there are [`WorkerKind`] variants:
//! `hype` is not independently scheduled. The extractor worker owns it
//! and spawns it per shard.
//!
//! [`WorkerKind`]: crate::config::WorkerKind

use brain_core::MemoryId;
use brain_metadata::tables::memory::MEMORIES_TABLE;

use crate::context::WorkerContext;

pub mod access_boost;
pub mod ambiguity_resolver;
pub mod audit_log_sweeper;
pub mod auto_edge;
pub mod backfill;
pub mod cache_evict;
pub mod causal_edge;
pub mod confidence_sweep;
pub mod consolidation;
pub mod counter_reconcile;
pub mod decay;
pub mod edge_scrub;
pub mod entity_collect;
pub mod entity_gc;
pub mod extractor;
pub mod forget_cascade;
pub mod hype;
pub mod idempotency_cleanup;
pub mod llm_cache_sweeper;
pub mod predicate_gc;
pub mod question_bridge;
pub mod residency;
pub mod schema_migration;
pub mod slot_reclaim;
pub mod snapshot;
pub mod space_graph_warm;
pub mod stale_extraction_detector;
pub mod statement_embed;
pub mod statement_reclaim;
pub mod statistics;
pub mod supersession_sweeper;
pub mod temporal_edge;
pub mod wal_retention;

/// A row's owning tenant scope: `(namespace_id, space_id_bytes)`.
///
/// Both halves are needed to place a derived row. A write carrying only the
/// space lands under `NamespaceId::SYSTEM`, because that is what
/// `Write::from_phases` defaults to, and the result is invisible to the
/// tenant that owns the memories it was derived from.
pub type Scope = (u32, [u8; 16]);

/// Read a memory's owning scope from `MEMORIES_TABLE`.
///
/// Returns `None` when the row is absent — a memory that cannot be
/// tenant-placed never receives a derived edge, which the apply layer's
/// Link tenant wall would enforce in any case.
/// # The id names its own store
///
/// The lookup goes to the namespace the id itself carries (`namespace 32` of
/// §0 **I1**'s layout), which is one cheap decode and no search. It must NOT
/// scan `sweep_targets()` for a first match: `MemoryId` is an enumerable
/// packed integer, and a first-match scan would be a cross-tenant read wearing
/// a by-id disguise. Resolving the one store the id names is not that scan —
/// a row under a namespace the id does not name is never reached.
///
/// A tenant row lives in its namespace's store and never in the shard-level
/// one, so reading the shard store here returned `None` for every real memory
/// and every edge worker dropped every candidate.
/// The `k` memories nearest `vector` inside one space, strongest first.
///
/// A probe of that space alone (§5): the space's exact scan at or below the
/// brute-force tier, its own graph above it. A retriever failure is logged
/// and reads as no neighbours, which a derivation worker treats as "nothing
/// to link" rather than as a reason to stop.
pub fn space_neighbours(
    ctx: &WorkerContext,
    scope: Scope,
    vector: &[f32; brain_index::VECTOR_DIM],
    k: usize,
    ef_search: Option<usize>,
) -> Vec<(MemoryId, f32)> {
    let mut config = brain_index::SemanticRetrieverConfig {
        top_k: k,
        similarity_threshold: f32::NEG_INFINITY,
        ..Default::default()
    };
    if let Some(ef) = ef_search {
        config.ef_search = ef.min(brain_index::SEMANTIC_EF_SEARCH_MAX);
    }
    config.filters.0.namespace_id = scope.0;
    config.filters.0.space_ids = vec![brain_core::SpaceId::from(scope.1)];
    match ctx.ops.semantic_retriever.retrieve(
        &brain_index::SemanticQuery::Vector(Box::new(*vector)),
        brain_index::SemanticScope::Memory,
        &config,
        None,
    ) {
        Ok(items) => items
            .into_iter()
            .filter_map(|item| match item.id {
                brain_index::RankedItemId::Memory(id) => Some((id, item.score)),
                _ => None,
            })
            .collect(),
        Err(e) => {
            tracing::warn!(
                target: "brain_workers",
                namespace = scope.0,
                error = %e,
                "space neighbour probe failed; treated as no neighbours",
            );
            Vec::new()
        }
    }
}

/// A memory's owning scope, or `None` when its row is absent or forgotten.
/// The row is authoritative for liveness; no index is consulted.
pub fn load_live_memory_scope(ctx: &WorkerContext, memory_id: MemoryId) -> Option<Scope> {
    let store = ctx.ops.executor.stores.memory_store(memory_id).ok()?;
    let rtxn = store.read_txn().ok()?;
    let table = rtxn.open_table(MEMORIES_TABLE).ok()?;
    let meta = table.get(&memory_id.to_be_bytes()).ok().flatten()?.value();
    meta.is_active()
        .then_some((meta.namespace_id, meta.space_id_bytes))
}

pub fn load_memory_scope(ctx: &WorkerContext, memory_id: MemoryId) -> Option<Scope> {
    ctx.ops
        .executor
        .stores
        .memory_store(memory_id)
        .ok()
        .and_then(|store| {
            let rtxn = store.read_txn().ok()?;
            rtxn.open_table(MEMORIES_TABLE)
                .ok()
                .and_then(|t| t.get(&memory_id.to_be_bytes()).ok().flatten())
                .map(|g| {
                    let meta = g.value();
                    (meta.namespace_id, meta.space_id_bytes)
                })
        })
}
