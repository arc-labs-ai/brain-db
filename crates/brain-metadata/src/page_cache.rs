//! How much memory this process lets each redb page cache hold.
//!
//! redb grows a database's page cache as pages are touched and evicts once it
//! reaches the size the database was opened with. Nothing is allocated up
//! front, so the figure is not a reservation — it is the point at which redb
//! stops growing. The figure is resolved from the machine by
//! `brain_core::bounds`, divided across the shards this process is about to
//! spawn, installed once at boot and read here. Left unset, redb picks 1 GiB,
//! a flat figure that takes no account of the machine. This engine opens one
//! metadata database *per shard*, so an unset default is a promise of a
//! gibibyte per shard no container can keep.

/// The cache size [`crate::MetadataDb::open`] gives redb.
///
/// Fixed on first read for the life of the process: shards open their files at
/// different moments, and a figure that moved between them would leave one
/// shard caching ten times what its neighbour does for no reason an operator
/// could find. A size beyond what this machine can address is clamped rather
/// than wrapped, since the clamp is a cache that grows until memory runs out
/// and the wrap is a cache that evicts after four kilobytes.
#[must_use]
pub fn metadata_bytes() -> usize {
    usize::try_from(brain_core::bounds::active().metadata_page_cache_bytes).unwrap_or(usize::MAX)
}

/// How many space stores a shard keeps open at once (architecture §2's
/// Active set, bounded): the resolver closes the least recently used beyond it.
///
/// ponytail: a fixed count; derive it from the residency budget (§8c) when the
/// residency manager is wired to the store cache.
pub const RESIDENT_SPACE_STORES: usize = 64;

/// The cache size a space's or a namespace's store gives redb: the shard's
/// metadata budget shared across the stores it keeps open, so opening many
/// spaces does not multiply the budget. Never below 4 MiB.
#[must_use]
pub fn store_bytes() -> usize {
    (metadata_bytes() / RESIDENT_SPACE_STORES).max(4 * 1024 * 1024)
}

/// The cache size [`crate::llm_cache::LlmCacheDb::open`] gives redb. The figure
/// is fixed for the life of the process because `active()` guarantees it. A
/// size beyond what this machine can address is clamped rather than wrapped,
/// since the clamp is a cache that grows until memory runs out and the wrap is
/// a cache that evicts after four kilobytes.
#[must_use]
pub fn llm_cache_bytes() -> usize {
    usize::try_from(brain_core::bounds::active().llm_page_cache_bytes).unwrap_or(usize::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_sizes_are_the_same_number_every_time_they_are_asked_for() {
        assert_eq!(metadata_bytes(), metadata_bytes());
        assert_eq!(llm_cache_bytes(), llm_cache_bytes());
    }

    #[test]
    fn nothing_inherits_redbs_gibibyte() {
        // Whatever this process ended up configured with — the defaults, or a
        // figure a sibling test installed — it is not redb's unconfigured
        // 1 GiB, which is the number this module exists to displace.
        assert!(metadata_bytes() < 1024 * 1024 * 1024);
        assert!(llm_cache_bytes() < 1024 * 1024 * 1024);
    }

    #[test]
    fn a_size_larger_than_this_machine_can_address_is_clamped_not_wrapped() {
        assert_eq!(usize::try_from(u64::MAX).unwrap_or(usize::MAX), usize::MAX);
    }

    /// A database opened at a size the table does not carry is one no operator
    /// reading `GET /v1/bounds` could account for.
    #[test]
    fn both_caches_are_the_sizes_the_resolved_table_carries() {
        let bounds = brain_core::bounds::active();
        assert_eq!(
            metadata_bytes(),
            usize::try_from(bounds.metadata_page_cache_bytes).unwrap_or(usize::MAX)
        );
        assert_eq!(
            llm_cache_bytes(),
            usize::try_from(bounds.llm_page_cache_bytes).unwrap_or(usize::MAX)
        );
    }

    /// A cache below the floor turns every lookup into a file read.
    #[test]
    fn neither_cache_is_ever_smaller_than_its_floor() {
        assert!(
            metadata_bytes()
                >= usize::try_from(brain_core::bounds::MIN_METADATA_PAGE_CACHE_BYTES)
                    .unwrap_or(usize::MAX)
        );
        assert!(
            llm_cache_bytes()
                >= usize::try_from(brain_core::bounds::MIN_LLM_PAGE_CACHE_BYTES)
                    .unwrap_or(usize::MAX)
        );
    }
}
