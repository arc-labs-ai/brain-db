//! Statistics update worker.
//!
//! Every 5 min, scans every space's `MEMORIES_TABLE` and refreshes
//! a per-shard `Stats` cache. The `ADMIN_STATS` handler holds a clone
//! of [`StatisticsUpdateWorker::cache_handle`] and reads the cache
//! without doing the scan itself.
//!
//! ## v1 deviations (documented)
//!
//! The `Stats` struct has nine fields; v1 fills five and leaves the
//! others as `Option::None`:
//! - `arena_used_bytes` / `arena_capacity_bytes` — no arena yet.
//! - `wal_size_bytes` — no WAL hookup.
//! - `metadata_size_bytes` — `OpsContext` doesn't hold the metadata
//!   filesystem path.
//!
//! The "histograms of salience / edge degree / age" belong to admin
//! tooling. v1 ships the counts + age range layer.

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use brain_metadata::tables::memory::MEMORIES_TABLE;
use parking_lot::RwLock;
use redb::ReadableTable;
use tracing::trace;

use crate::config::{WorkerConfig, WorkerKind};
use crate::context::WorkerContext;
use crate::error::WorkerError;
use crate::worker::Worker;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Stats {
    pub memory_count: u64,
    pub tombstone_count: u64,
    /// `tombstone_count / memory_count`, from the rows. `0.0` if empty.
    pub tombstone_ratio: f32,
    /// nanos since the oldest memory's `created_at`. `None` if empty.
    pub oldest_memory_age_nanos: Option<u64>,
    /// nanos since the newest memory's `created_at`. `None` if empty.
    pub newest_memory_age_nanos: Option<u64>,
    /// Wired from the arena.
    pub arena_used_bytes: Option<u64>,
    pub arena_capacity_bytes: Option<u64>,
    /// Wired from the WAL.
    pub wal_size_bytes: Option<u64>,
    /// Wired from the metadata file path.
    pub metadata_size_bytes: Option<u64>,
    /// Worker wall-clock when this snapshot was computed.
    pub computed_at_unix_nanos: u64,
}

pub struct StatisticsUpdateWorker {
    config: WorkerConfig,
    cache: Arc<RwLock<Stats>>,
}

impl StatisticsUpdateWorker {
    #[must_use]
    pub fn new() -> Self {
        Self {
            config: WorkerConfig::defaults_for(WorkerKind::Statistics),
            cache: Arc::new(RwLock::new(Stats::default())),
        }
    }

    #[must_use]
    pub fn with_config(mut self, cfg: WorkerConfig) -> Self {
        self.config = cfg;
        self
    }

    /// Cheap read-lock clone of the most recent snapshot.
    #[must_use]
    pub fn snapshot(&self) -> Stats {
        self.cache.read().clone()
    }

    /// Hand the cache handle to consumers (e.g., the `ADMIN_STATS`
    /// handler). Cloning bumps the `Arc` refcount.
    #[must_use]
    pub fn cache_handle(&self) -> Arc<RwLock<Stats>> {
        self.cache.clone()
    }
}

impl Default for StatisticsUpdateWorker {
    fn default() -> Self {
        Self::new()
    }
}

impl Worker for StatisticsUpdateWorker {
    fn name(&self) -> &'static str {
        WorkerKind::Statistics.name()
    }
    fn kind(&self) -> WorkerKind {
        WorkerKind::Statistics
    }
    fn config(&self) -> WorkerConfig {
        self.config.clone()
    }
    fn run_cycle<'a>(
        &'a self,
        ctx: &'a WorkerContext,
    ) -> Pin<Box<dyn Future<Output = Result<usize, WorkerError>> + 'a>> {
        Box::pin(do_stats_cycle(self, ctx))
    }
}

async fn do_stats_cycle(
    worker: &StatisticsUpdateWorker,
    ctx: &WorkerContext,
) -> Result<usize, WorkerError> {
    let started = Instant::now();
    let now_nanos = now_unix_nanos();
    let mut memory_count = 0;
    let mut tombstone_count = 0;
    let mut oldest_created: Option<u64> = None;
    let mut newest_created: Option<u64> = None;
    for metadata in ctx.ops.executor.stores.sweep_targets() {
        let (count, forgotten, oldest, newest) = scan_memories(&metadata)?;
        memory_count += count;
        tombstone_count += forgotten;
        if let Some(value) = oldest {
            oldest_created = Some(oldest_created.map_or(value, |prior| prior.min(value)));
        }
        if let Some(value) = newest {
            newest_created = Some(newest_created.map_or(value, |prior| prior.max(value)));
        }
    }
    if memory_count == 0 {
        oldest_created = None;
        newest_created = None;
    }
    // From the rows, which are authoritative: the share of memory rows a
    // FORGET has soft-tombstoned.
    let tombstone_ratio = if memory_count == 0 {
        0.0
    } else {
        tombstone_count as f32 / memory_count as f32
    };

    let snapshot = Stats {
        memory_count,
        tombstone_count,
        tombstone_ratio,
        oldest_memory_age_nanos: oldest_created.map(|c| now_nanos.saturating_sub(c)),
        newest_memory_age_nanos: newest_created.map(|c| now_nanos.saturating_sub(c)),
        arena_used_bytes: None,
        arena_capacity_bytes: None,
        wal_size_bytes: None,
        metadata_size_bytes: None,
        computed_at_unix_nanos: now_nanos,
    };
    *worker.cache.write() = snapshot;

    trace!(
        memory_count,
        tombstone_count,
        cycle_ms = started.elapsed().as_millis() as u64,
        "statistics update cycle"
    );
    Ok(1)
}

fn scan_memories(
    metadata: &brain_planner::SharedMetadataDb,
) -> Result<(u64, u64, Option<u64>, Option<u64>), WorkerError> {
    let rtxn = metadata
        .read_txn()
        .map_err(|e| WorkerError::Ops(format!("stats rtxn: {e:?}")))?;
    let table = rtxn
        .open_table(MEMORIES_TABLE)
        .map_err(|e| WorkerError::Ops(format!("open MEMORIES: {e:?}")))?;

    let mut count = 0u64;
    let mut forgotten = 0u64;
    let mut oldest: Option<u64> = None;
    let mut newest: Option<u64> = None;
    for entry in table
        .iter()
        .map_err(|e| WorkerError::Ops(format!("MEMORIES iter: {e:?}")))?
    {
        let (_, value) = entry.map_err(|e| WorkerError::Ops(format!("memory row: {e:?}")))?;
        let meta = value.value();
        count += 1;
        forgotten += u64::from(!meta.is_active());
        let c = meta.created_at_unix_nanos;
        oldest = Some(oldest.map_or(c, |o| o.min(c)));
        newest = Some(newest.map_or(c, |n| n.max(c)));
    }
    Ok((count, forgotten, oldest, newest))
}

fn now_unix_nanos() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| u64::try_from(d.as_nanos()).unwrap_or(u64::MAX))
        .unwrap_or(0)
}

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use brain_core::{MemoryId, MemoryKind, SessionId, SpaceId};
    use brain_embed::{Dispatcher, VECTOR_DIM};
    use brain_metadata::tables::memory::MemoryMetadata;
    use brain_metadata::MetadataDb;
    use std::rc::Rc;

    use std::sync::atomic::AtomicBool;
    use std::sync::Arc;

    struct NoopDispatcher;
    impl Dispatcher for NoopDispatcher {
        fn embed<'a>(&'a self, _text: &'a str) -> brain_embed::EmbedFuture<'a> {
            Box::pin(async move { Ok([0.0_f32; VECTOR_DIM]) })
        }
        fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
            Box::pin(async move { Ok(vec![[0.0_f32; VECTOR_DIM]; texts.len()]) })
        }
        fn query_prefix(&self) -> &str {
            ""
        }
        fn fingerprint(&self) -> [u8; 16] {
            [0; 16]
        }
    }

    struct Fixture {
        _dir: tempfile::TempDir,
        metadata: Arc<MetadataDb>,
        ctx: WorkerContext,
    }

    fn fixture() -> Fixture {
        let dir = tempfile::tempdir().unwrap();

        let dispatcher: Arc<dyn Dispatcher> = Arc::new(NoopDispatcher);

        let fx = crate::test_support::shard_fixture(dir.path(), dispatcher);
        // The store the sweep reaches, not the shard store.
        let metadata = fx.tenant.clone();
        let executor = fx.executor;

        let ops = Rc::new(brain_ops::test_support::ops_context_for_tests_owning_tempdir(executor));
        Fixture {
            _dir: dir,
            metadata,
            ctx: WorkerContext {
                ops,
                shutdown: Arc::new(AtomicBool::new(false)),
            },
        }
    }

    fn seed_memory(
        metadata: &MetadataDb,
        slot: u64,
        namespace: brain_core::NamespaceId,
        created: u64,
    ) {
        let id = MemoryId::pack(namespace.raw(), slot, 0);
        let row = MemoryMetadata::new_active(
            id,
            namespace,
            SpaceId::default(),
            SessionId::DEFAULT,
            id.slot(),
            id.version(),
            None,
            brain_core::TrustTier::Observed,
            MemoryKind::Episodic,
            [0; 16],
            0.5,
            1,
            created,
        );
        let txn = metadata.write_txn().unwrap();
        txn.open_table(MEMORIES_TABLE)
            .unwrap()
            .insert(id.to_be_bytes(), row)
            .unwrap();
        txn.commit().unwrap();
    }

    #[test]
    fn aggregates_memories_in_two_namespaces_and_keeps_age_extrema() {
        let fx = fixture();
        let (namespace_a, namespace_b) = brain_ops::test_support::two_namespaces(&fx.metadata);
        seed_memory(&fx.metadata, 100, namespace_a, 1_700_000_000_000_000_000);
        seed_memory(&fx.metadata, 101, namespace_b, 1_750_000_000_000_000_000);

        let worker = StatisticsUpdateWorker::new();
        futures_lite::future::block_on(do_stats_cycle(&worker, &fx.ctx)).unwrap();
        let stats = worker.snapshot();
        assert_eq!(stats.memory_count, 2);
        assert!(stats.oldest_memory_age_nanos.unwrap() > stats.newest_memory_age_nanos.unwrap());
    }
}
