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
use redb::ReadableTable;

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
mod cycle_deadline;
pub mod decay;
pub mod edge_scrub;
pub mod entity_collect;
pub mod entity_gc;
pub mod extractor;
pub mod forget_cascade;
pub mod frame_reclaim;
pub mod hnsw_maint;
mod hype;
mod hype_refresh;
pub mod idempotency_cleanup;
pub mod llm_cache_sweeper;
pub mod predicate_gc;
mod question_bridge;
mod residency;
pub mod schema_migration;
pub mod slot_reclaim;
pub mod snapshot;
mod space_backoff;
pub mod space_consolidation;
mod space_derivation;
pub mod space_entity_index;
pub mod space_graph_warm;
pub mod space_link;
pub mod stale_extraction_detector;
pub mod statement_embed;
pub mod statement_reclaim;
pub mod supersession_sweeper;
pub mod temporal_edge;
pub mod wal_retention;

pub use hype::{HypeGenOutcome, HypeGenerator};
pub use residency::{
    DisabledResidencySource, ResidencyPass, ResidencyPassError, ResidencyPassFuture,
    ResidencySource, ResidencyWorker,
};
pub use space_derivation::{
    plan_space_graph, DerivationMemberOutcome, PlannedSpaceGraph, PortFuture,
    SpaceDerivationCommitted, SpaceDerivationInput, SpaceDerivationPort, SpaceDerivationPortError,
    SpaceDerivationTarget, SpaceVocabulary, SPACE_TARGETS_PER_CYCLE,
};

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
pub fn load_memory_scope(ctx: &WorkerContext, memory_id: MemoryId) -> Option<Scope> {
    ctx.ops
        .executor
        .stores
        .get(memory_id.namespace())
        .ok()
        .and_then(|store| {
            let rtxn = store.read_txn().ok()?;
            rtxn.open_table(MEMORIES_TABLE).ok().and_then(|t| {
                t.get(&memory_id.to_be_bytes()).ok().flatten().map(|g| {
                    let meta = g.value();
                    (meta.namespace_id, meta.space_id_bytes)
                })
            })
        })
}
