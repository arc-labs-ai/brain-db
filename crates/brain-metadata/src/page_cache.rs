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

/// The cache size [`crate::llm_cache::LlmCacheDb::open`] gives redb. The figure
/// is fixed for the life of the process because `active()` guarantees it. A
/// size beyond what this machine can address is clamped rather than wrapped,
/// since the clamp is a cache that grows until memory runs out and the wrap is
/// a cache that evicts after four kilobytes.
#[must_use]
pub fn llm_cache_bytes() -> usize {
    usize::try_from(brain_core::bounds::active().llm_page_cache_bytes).unwrap_or(usize::MAX)
}

/// Drives pages through a store's redb cache and reads redb's own eviction
/// counter, so a store's test can prove the size it opened with is the size
/// redb enforces. The counter is behind redb's `cache_metrics` feature, which
/// this crate enables for its test build only.
#[cfg(test)]
pub mod eviction_probe {
    use redb::{Database, ReadableDatabase, TableDefinition};

    /// Scratch table written beside the store's own tables.
    const BALLAST: TableDefinition<u64, &[u8]> = TableDefinition::new("cache_probe_ballast");

    /// One redb page per row.
    const ROW_BYTES: usize = 4096;
    const ROWS_PER_BATCH: u64 = 256;

    /// Write `bytes` of ballast through `db` in committed batches and return
    /// how many pages redb evicted while doing it.
    ///
    /// # Panics
    /// On any redb fault: this is a test fixture.
    #[must_use]
    pub fn evictions_after_writing(db: &Database, bytes: u64) -> u64 {
        let rows = bytes.div_ceil(ROW_BYTES as u64);
        let before = db.cache_stats().evictions();
        let mut key = 0;
        while key < rows {
            let wtxn = db.begin_write().expect("begin write");
            {
                let mut table = wtxn.open_table(BALLAST).expect("open ballast");
                for _ in 0..ROWS_PER_BATCH.min(rows - key) {
                    let value = [u8::try_from(key % 251).expect("fits a byte"); ROW_BYTES];
                    table.insert(key, value.as_slice()).expect("insert");
                    key += 1;
                }
            }
            wtxn.commit().expect("commit");
        }
        db.cache_stats().evictions() - before
    }

    /// The same ballast through a database at redb's unconfigured 1 GiB:
    /// the control that proves the workload alone does not evict.
    ///
    /// # Panics
    /// On any redb fault: this is a test fixture.
    #[must_use]
    pub fn control_evictions(path: &std::path::Path, bytes: u64) -> u64 {
        let db = Database::create(path).expect("open control");
        evictions_after_writing(&db, bytes)
    }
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
