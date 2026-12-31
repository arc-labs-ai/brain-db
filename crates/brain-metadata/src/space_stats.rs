//! Per-space statistics: a bitmap index of a space's memories by kind,
//! session, creation day and tombstone state, with a separate lifecycle timeline.
//!
//! Every change to a memory row moves its slot between bitmaps in the same
//! redb write transaction as the row, so the index commits, replays and
//! aborts with the rows it describes. A change touches at most three
//! containers, each one row holding the slots that share `slot >> 16`, so the
//! cost of a write does not grow with the space.
//!
//! The live, tombstone and session counts are the space's registry row
//! ([`crate::tables::space::SpaceMetadata`]); this index adds membership.
//!
//! The index is bounded per space by a [`StatsBudget`]. An add the budget
//! refuses saturates its facet: the facet takes no further adds, removals
//! still apply, and reads of it answer [`StatsAnswer::Unindexed`] so a caller
//! falls back to a scan rather than trusting a partial set.

mod facet_changes;
mod graph_rows;
mod header;
mod image;
mod index_prefix;
mod lifecycle;
mod provider;
mod reclaim_due;
mod reconcile;
mod state;
mod store;

pub use facet_changes::{
    facet_change_position, record_entity_facet_change, record_facet_change, visit_facet_changes,
    FacetChange,
};
pub use graph_rows::{
    materialize_statement_rows, publish_clock_frame, published_head_time, statement_snapshot,
    GraphRowTable, OpenStatementRows, ResidentStatementChanges, ResidentStatementIndexMaintainer,
    StatementChange, StatementIndexMaintainer, StatementMaintainers, StatementRowWriter,
    StatementWriteTransaction, UndecodableObject,
};
pub use header::{ControlState, SpaceStatsError, SpaceStatsHeader, StatsBudget, HEADER_LEN};
pub use image::{
    Entries, GraphCensus, IdentityChanged, StatsDelta, StatsDimension, StatsFacet, StatsImage,
};
pub use index_prefix::{
    materialize as materialize_index_counts, ordered_time, purge as purge_index_counts,
    require_layout as require_index_count_layout, CountPopulation, IndexCounts, IndexEstimate,
    IndexPrefix, ObservedPrefixCount, PhysicalPrefix, PostingEnd, PrefixCount, PrefixObservation,
    PrefixPin, PrefixPublication, PrefixReader, PrefixWriter, PublishedCount, TimeIndex,
};
#[cfg(test)]
pub use lifecycle::purge_fixture as lifecycle_purge_fixture;
pub use lifecycle::{
    purge_lifecycle, read_lifecycle_count, walk_lifecycle_timeline, LifecycleTimelineError,
    LifecycleTimelinePosition, LifecycleTimelineWalk, MemoryLifecycleState,
};
pub use provider::{RedbSpaceStats, SpaceCounts, StatsAnswer, StatsProvider};
pub use reclaim_due::{oldest_tombstone, reclaim_due};
pub use reconcile::{
    reconcile_space_stats, StatsRebuildError, StatsRebuildProgress, StatsRebuildScan,
    StatsRebuildWriter, StatsReconcile,
};
pub use state::read_space_state;
pub use store::{
    initialize_empty_derived_stats, materialize, publish_derived_readiness, purge_space_stats,
    record_graph_transition, record_resident_cardinality, record_transition, DerivedReadiness,
    DerivedReadinessError, ResidentCardinality, StatsWork, SPACE_STATS_TABLE,
};

#[cfg(test)]
mod fixtures {
    use brain_core::{MemoryId, MemoryKind, NamespaceId, SessionId, SpaceId, TrustTier};

    use crate::tables::memory::{flags, MemoryMetadata};

    pub const NAMESPACE: u32 = 7;
    pub const SPACE: [u8; 16] = [4; 16];

    /// A memory row of the fixture space with the given facets.
    pub fn row(slot: u64, kind: u8, session: u64, created: u64, active: bool) -> MemoryMetadata {
        let mut row = MemoryMetadata::new_active(
            MemoryId::pack(NAMESPACE, slot, 1),
            NamespaceId::from(NAMESPACE),
            SpaceId::from(SPACE),
            SessionId(session),
            slot,
            1,
            None,
            TrustTier::Observed,
            MemoryKind::Episodic,
            [0; 16],
            0.5,
            0,
            created,
        );
        row.kind = kind;
        if !active {
            row.flags &= !flags::ACTIVE;
            row.tombstoned_at_unix_nanos = Some(created + 1);
        }
        row
    }
}
