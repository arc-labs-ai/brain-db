//! Counter reconciliation worker.
//!
//! Walks `MEMORIES_TABLE` and verifies each row's `edges_out_count` /
//! `edges_in_count` against the live edge tables. Complete table walks also
//! reconcile each observed space's live and tombstoned memory counts.
//! Drift is expected to be near-zero in normal operation; a non-trivial
//! rate indicates a bug worth investigating.
//!
//! Session memory counts, space session counts, and per-shard cluster totals
//! are not reconciled by this worker.

use std::collections::BTreeMap;
use std::future::Future;
use std::pin::Pin;
use std::time::{Duration, Instant};

use brain_core::MemoryId;
use brain_metadata::tables::edge::{list_memory_edges_from, list_memory_edges_to};
use brain_metadata::tables::memory::{MemoryMetadata, MEMORIES_TABLE};
use brain_metadata::tables::space::{space_key, SPACES_TABLE};
use parking_lot::Mutex;
use redb::ReadableTable;
use tracing::trace;

use crate::config::{WorkerConfig, WorkerKind};
use crate::context::WorkerContext;
use crate::error::WorkerError;
use crate::worker::Worker;

pub struct CounterReconcileWorker {
    config: WorkerConfig,
    /// Cursor across cycles. Walks `MEMORIES_TABLE` above this key.
    /// `None` means start. Lost on restart.
    cursor: Mutex<Option<MemoryId>>,
}

impl CounterReconcileWorker {
    #[must_use]
    pub fn new() -> Self {
        Self {
            config: WorkerConfig::defaults_for(WorkerKind::CounterReconcile),
            cursor: Mutex::new(None),
        }
    }

    #[must_use]
    pub fn with_config(mut self, cfg: WorkerConfig) -> Self {
        self.config = cfg;
        self
    }
}

impl Default for CounterReconcileWorker {
    fn default() -> Self {
        Self::new()
    }
}

impl Worker for CounterReconcileWorker {
    fn name(&self) -> &'static str {
        WorkerKind::CounterReconcile.name()
    }
    fn kind(&self) -> WorkerKind {
        WorkerKind::CounterReconcile
    }
    fn config(&self) -> WorkerConfig {
        self.config.clone()
    }
    fn run_cycle<'a>(
        &'a self,
        ctx: &'a WorkerContext,
    ) -> Pin<Box<dyn Future<Output = Result<usize, WorkerError>> + 'a>> {
        Box::pin(do_reconcile_cycle(self, ctx))
    }
}

async fn do_reconcile_cycle(
    worker: &CounterReconcileWorker,
    ctx: &WorkerContext,
) -> Result<usize, WorkerError> {
    let cfg = worker.config.clone();
    if cfg.batch_size == 0 {
        return Ok(0);
    }
    let started = Instant::now();
    let start_cursor = *worker.cursor.lock();
    let mut total_fixed = 0usize;

    for metadata in ctx.ops.executor.stores.sweep_targets() {
        // Keep memory mutations from invalidating the tallies before repair.
        let wtxn = metadata
            .write_txn()
            .map_err(|e| WorkerError::Ops(format!("reconcile wtxn: {e:?}")))?;
        let snapshot = collect_mismatches(&metadata, start_cursor, &cfg, &started)?;

        let mut fixed = 0usize;
        let mut spaces_fixed = 0usize;
        if !snapshot.mismatches.is_empty() || !snapshot.space_mismatches.is_empty() {
            {
                let mut memories = wtxn
                    .open_table(MEMORIES_TABLE)
                    .map_err(|e| WorkerError::Ops(format!("open MEMORIES: {e:?}")))?;
                for (id, true_out, true_in) in &snapshot.mismatches {
                    let key = id.to_be_bytes();
                    let row = memories
                        .get(key)
                        .map_err(|e| WorkerError::Ops(format!("memory get: {e:?}")))?
                        .map(|a| a.value());
                    let Some(mut row) = row else { continue };
                    if row.edges_out_count == *true_out && row.edges_in_count == *true_in {
                        continue;
                    }
                    row.edges_out_count = *true_out;
                    row.edges_in_count = *true_in;
                    memories
                        .insert(key, row)
                        .map_err(|e| WorkerError::Ops(format!("memory update: {e:?}")))?;
                    fixed += 1;
                }
            }
            if !snapshot.space_mismatches.is_empty() {
                let mut spaces = wtxn
                    .open_table(SPACES_TABLE)
                    .map_err(|e| WorkerError::Ops(format!("open SPACES: {e:?}")))?;
                for (key, counts) in &snapshot.space_mismatches {
                    let row = spaces
                        .get(*key)
                        .map_err(|e| WorkerError::Ops(format!("space get: {e:?}")))?
                        .map(|a| a.value());
                    let Some(mut row) = row else { continue };
                    if row.memory_count == counts.live
                        && row.tombstone_count == counts.tombstoned
                    {
                        continue;
                    }
                    row.memory_count = counts.live;
                    row.tombstone_count = counts.tombstoned;
                    spaces
                        .insert(*key, row)
                        .map_err(|e| WorkerError::Ops(format!("space update: {e:?}")))?;
                    spaces_fixed += 1;
                }
            }
            wtxn.commit()
                .map_err(|e| WorkerError::Ops(format!("reconcile commit: {e:?}")))?;
        }

        // Advance / wrap cursor.
        {
            let mut cursor = worker.cursor.lock();
            *cursor = if snapshot.scanned_to_end {
                None
            } else {
                snapshot.last_scanned
            };
        }

        if !snapshot.candidates_checked.is_empty() {
            let drift_rate =
                snapshot.mismatches.len() as f32 / snapshot.candidates_checked.len() as f32;
            let space_denominator = snapshot.spaces_checked.max(1) as f32;
            let space_memory_drift_rate =
                snapshot.space_memory_mismatches as f32 / space_denominator;
            let space_tombstone_drift_rate =
                snapshot.space_tombstone_mismatches as f32 / space_denominator;
            trace!(
                scanned = snapshot.candidates_checked.len(),
                mismatched = snapshot.mismatches.len(),
                fixed,
                drift_rate,
                spaces_checked = snapshot.spaces_checked,
                space_memory_mismatched = snapshot.space_memory_mismatches,
                space_tombstone_mismatched = snapshot.space_tombstone_mismatches,
                spaces_fixed,
                space_memory_drift_rate,
                space_tombstone_drift_rate,
                cycle_ms = started.elapsed().as_millis() as u64,
                "counter reconciliation cycle"
            );
        }
        total_fixed = total_fixed.saturating_add(fixed).saturating_add(spaces_fixed);
    }
    Ok(total_fixed)
}

#[derive(Default)]
struct SpaceCounts {
    live: u64,
    tombstoned: u64,
}

struct ReconcileSnapshot {
    candidates_checked: Vec<MemoryId>,
    /// (memory_id, true_edges_out, true_edges_in) for rows whose
    /// stored counts disagree with reality.
    mismatches: Vec<(MemoryId, u32, u32)>,
    space_mismatches: Vec<([u8; 20], SpaceCounts)>,
    spaces_checked: usize,
    space_memory_mismatches: usize,
    space_tombstone_mismatches: usize,
    last_scanned: Option<MemoryId>,
    scanned_to_end: bool,
}

fn collect_mismatches(
    metadata: &brain_planner::SharedMetadataDb,
    start_cursor: Option<MemoryId>,
    cfg: &WorkerConfig,
    started: &Instant,
) -> Result<ReconcileSnapshot, WorkerError> {
    let rtxn = metadata
        .read_txn()
        .map_err(|e| WorkerError::Ops(format!("reconcile rtxn: {e:?}")))?;
    let memories = rtxn
        .open_table(MEMORIES_TABLE)
        .map_err(|e| WorkerError::Ops(format!("open MEMORIES: {e:?}")))?;

    let from_key: [u8; 16] = match start_cursor {
        Some(id) => bump_be_u128(id.to_be_bytes()),
        None => [0u8; 16],
    };

    let mut candidates_checked = Vec::with_capacity(cfg.batch_size.min(1024));
    let mut mismatches = Vec::new();
    let mut space_counts: BTreeMap<[u8; 20], SpaceCounts> = BTreeMap::new();
    let mut last_scanned: Option<MemoryId> = start_cursor;
    let mut scanned_to_end = true;

    for entry in memories
        .range(from_key..)
        .map_err(|e| WorkerError::Ops(format!("MEMORIES range: {e:?}")))?
    {
        let (key, value) = entry.map_err(|e| WorkerError::Ops(format!("memory row: {e:?}")))?;
        let id = MemoryId::from_be_bytes(key.value());
        last_scanned = Some(id);
        let meta: MemoryMetadata = value.value();
        if start_cursor.is_none() {
            let counts = space_counts
                .entry(space_key(meta.namespace_id, meta.space_id_bytes))
                .or_default();
            if meta.is_active() {
                counts.live += 1;
            } else {
                counts.tombstoned += 1;
            }
        }

        let true_out = list_memory_edges_from(&rtxn, id, None, 1)
            .map(|p| p.total)
            .map_err(|e| WorkerError::Ops(format!("edge from scan: {e:?}")))?;
        let true_in = list_memory_edges_to(&rtxn, id, None, 1)
            .map(|p| p.total)
            .map_err(|e| WorkerError::Ops(format!("edge to scan: {e:?}")))?;
        candidates_checked.push(id);
        if meta.edges_out_count as u64 != true_out || meta.edges_in_count as u64 != true_in {
            // Saturating cast — u32 truncation is acceptable; counts
            // exceeding u32::MAX are pathological.
            let to = u32::try_from(true_out).unwrap_or(u32::MAX);
            let ti = u32::try_from(true_in).unwrap_or(u32::MAX);
            mismatches.push((id, to, ti));
        }

        if candidates_checked.len() >= cfg.batch_size {
            scanned_to_end = false;
            break;
        }
        if started.elapsed() >= cfg.max_runtime {
            scanned_to_end = false;
            break;
        }
    }

    let mut space_mismatches = Vec::new();
    let mut spaces_checked = 0usize;
    let mut space_memory_mismatches = 0usize;
    let mut space_tombstone_mismatches = 0usize;
    // Memory IDs do not group rows by space. A tally is complete only when
    // this cycle starts without a cursor and reaches the end of the table.
    // Partial walks and resumed suffixes must never repair space counters.
    if start_cursor.is_none() && scanned_to_end {
        let spaces = rtxn
            .open_table(SPACES_TABLE)
            .map_err(|e| WorkerError::Ops(format!("open SPACES: {e:?}")))?;
        for (key, counts) in space_counts {
            if started.elapsed() >= cfg.max_runtime {
                break;
            }
            let row = spaces
                .get(key)
                .map_err(|e| WorkerError::Ops(format!("space get: {e:?}")))?
                .map(|a| a.value());
            let Some(row) = row else { continue };
            spaces_checked += 1;
            let live_drift = row.memory_count != counts.live;
            let tombstone_drift = row.tombstone_count != counts.tombstoned;
            space_memory_mismatches += usize::from(live_drift);
            space_tombstone_mismatches += usize::from(tombstone_drift);
            if live_drift || tombstone_drift {
                space_mismatches.push((key, counts));
            }
        }
    }

    Ok(ReconcileSnapshot {
        candidates_checked,
        mismatches,
        space_mismatches,
        spaces_checked,
        space_memory_mismatches,
        space_tombstone_mismatches,
        last_scanned,
        scanned_to_end,
    })
}

fn bump_be_u128(mut bytes: [u8; 16]) -> [u8; 16] {
    for i in (0..16).rev() {
        let (v, overflow) = bytes[i].overflowing_add(1);
        bytes[i] = v;
        if !overflow {
            return bytes;
        }
    }
    [0xFFu8; 16]
}

// Silence unused-import in some build configs.
fn _bind_duration(_: Duration) {}

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use brain_core::{MemoryId, MemoryKind, NamespaceId, SessionId, SpaceId};
    use brain_embed::{Dispatcher, VECTOR_DIM};
    use brain_metadata::tables::memory::MemoryMetadata;
    use brain_metadata::tables::space::SpaceMetadata;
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

    fn seed_drifting_memory(metadata: &MetadataDb, slot: u64, namespace: NamespaceId) -> MemoryId {
        let id = MemoryId::pack(namespace.raw(), slot, 0);
        let mut row = MemoryMetadata::new_active(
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
            1_700_000_000_000_000_000,
        );
        row.edges_out_count = 1;
        row.edges_in_count = 1;
        let txn = metadata.write_txn().unwrap();
        txn.open_table(MEMORIES_TABLE)
            .unwrap()
            .insert(id.to_be_bytes(), row)
            .unwrap();
        txn.commit().unwrap();
        id
    }

    fn seed_space(
        metadata: &MetadataDb,
        namespace: NamespaceId,
        space: SpaceId,
        live: u64,
        tombstoned: u64,
    ) -> SpaceMetadata {
        let mut row = SpaceMetadata::new(42, "test:space".into(), Some(vec![1, 2, 3]));
        row.memory_count = live;
        row.tombstone_count = tombstoned;
        row.session_count = 7;
        let txn = metadata.write_txn().unwrap();
        txn.open_table(SPACES_TABLE)
            .unwrap()
            .insert(space_key(namespace.raw(), space.into()), row.clone())
            .unwrap();
        txn.commit().unwrap();
        row
    }

    fn seed_space_memory(
        metadata: &MetadataDb,
        slot: u64,
        namespace: NamespaceId,
        space: SpaceId,
        active: bool,
    ) -> MemoryId {
        let id = MemoryId::pack(namespace.raw(), slot, 0);
        let mut row = MemoryMetadata::new_active(
            id,
            namespace,
            space,
            SessionId::DEFAULT,
            id.slot(),
            id.version(),
            None,
            brain_core::TrustTier::Observed,
            MemoryKind::Episodic,
            [0; 16],
            0.5,
            1,
            1_700_000_000_000_000_000,
        );
        row.set_flag(brain_metadata::tables::memory::flags::ACTIVE, active);
        let txn = metadata.write_txn().unwrap();
        txn.open_table(MEMORIES_TABLE)
            .unwrap()
            .insert(id.to_be_bytes(), row)
            .unwrap();
        txn.commit().unwrap();
        id
    }

    fn read_space(metadata: &MetadataDb, namespace: NamespaceId, space: SpaceId) -> SpaceMetadata {
        let txn = metadata.read_txn().unwrap();
        let table = txn.open_table(SPACES_TABLE).unwrap();
        let row = table
            .get(space_key(namespace.raw(), space.into()))
            .unwrap()
            .unwrap()
            .value();
        row
    }

    fn space_worker() -> CounterReconcileWorker {
        let mut config = WorkerConfig::defaults_for(WorkerKind::CounterReconcile);
        config.batch_size = 4096;
        CounterReconcileWorker::new().with_config(config)
    }

    #[test]
    fn corrects_space_memory_count_down() {
        let fx = fixture();
        let namespace = NamespaceId::SYSTEM;
        let space = SpaceId::default();
        let mut expected = seed_space(&fx.metadata, namespace, space, 99, 0);
        seed_space_memory(&fx.metadata, 100, namespace, space, true);
        let worker = space_worker();
        let snapshot =
            collect_mismatches(&fx.metadata, None, &worker.config, &Instant::now()).unwrap();
        assert_eq!(snapshot.space_memory_mismatches, 1);
        assert_eq!(snapshot.space_tombstone_mismatches, 0);

        let fixed = futures_lite::future::block_on(do_reconcile_cycle(&worker, &fx.ctx)).unwrap();
        assert_eq!(fixed, 1);
        expected.memory_count = 1;
        assert_eq!(read_space(&fx.metadata, namespace, space), expected);
    }

    #[test]
    fn corrects_space_tombstone_count_up() {
        let fx = fixture();
        let namespace = NamespaceId::SYSTEM;
        let space = SpaceId::default();
        let mut expected = seed_space(&fx.metadata, namespace, space, 0, 0);
        seed_space_memory(&fx.metadata, 100, namespace, space, false);
        let worker = space_worker();
        let snapshot =
            collect_mismatches(&fx.metadata, None, &worker.config, &Instant::now()).unwrap();
        assert_eq!(snapshot.space_memory_mismatches, 0);
        assert_eq!(snapshot.space_tombstone_mismatches, 1);

        let fixed = futures_lite::future::block_on(do_reconcile_cycle(&worker, &fx.ctx)).unwrap();
        assert_eq!(fixed, 1);
        expected.tombstone_count = 1;
        assert_eq!(read_space(&fx.metadata, namespace, space), expected);
    }

    #[test]
    fn correct_space_counters_are_untouched_and_report_zero_drift() {
        let fx = fixture();
        let namespace = NamespaceId::SYSTEM;
        let space = SpaceId::default();
        let expected = seed_space(&fx.metadata, namespace, space, 1, 1);
        seed_space_memory(&fx.metadata, 100, namespace, space, true);
        seed_space_memory(&fx.metadata, 101, namespace, space, false);
        let worker = space_worker();
        let snapshot =
            collect_mismatches(&fx.metadata, None, &worker.config, &Instant::now()).unwrap();
        assert_eq!(snapshot.spaces_checked, 1);
        assert_eq!(snapshot.space_memory_mismatches, 0);
        assert_eq!(snapshot.space_tombstone_mismatches, 0);
        assert!(snapshot.space_mismatches.is_empty());

        let fixed = futures_lite::future::block_on(do_reconcile_cycle(&worker, &fx.ctx)).unwrap();
        assert_eq!(fixed, 0);
        assert_eq!(read_space(&fx.metadata, namespace, space), expected);
    }

    #[test]
    fn tombstoned_rows_count_only_toward_space_tombstones() {
        let fx = fixture();
        let namespace = NamespaceId::SYSTEM;
        let space = SpaceId::default();
        let mut expected = seed_space(&fx.metadata, namespace, space, 2, 0);
        seed_space_memory(&fx.metadata, 100, namespace, space, true);
        seed_space_memory(&fx.metadata, 101, namespace, space, false);
        let worker = space_worker();

        let fixed = futures_lite::future::block_on(do_reconcile_cycle(&worker, &fx.ctx)).unwrap();
        assert_eq!(fixed, 1);
        expected.memory_count = 1;
        expected.tombstone_count = 1;
        let actual = read_space(&fx.metadata, namespace, space);
        assert_eq!(actual, expected);
        assert_eq!(actual.rows_scanned(), 2);
    }

    #[test]
    fn partial_walk_and_resumed_suffix_do_not_write_space_counters() {
        let fx = fixture();
        let namespace = NamespaceId::SYSTEM;
        let space = SpaceId::default();
        let expected = seed_space(&fx.metadata, namespace, space, 99, 99);
        seed_space_memory(&fx.metadata, 100, namespace, space, true);
        seed_space_memory(&fx.metadata, 101, namespace, space, false);
        seed_space_memory(&fx.metadata, 102, namespace, space, true);
        let mut config = WorkerConfig::defaults_for(WorkerKind::CounterReconcile);
        config.batch_size = 2;
        let worker = CounterReconcileWorker::new().with_config(config);

        for cycle in 0..2 {
            let snapshot = collect_mismatches(
                &fx.metadata,
                *worker.cursor.lock(),
                &worker.config,
                &Instant::now(),
            )
            .unwrap();
            assert_eq!(snapshot.scanned_to_end, cycle == 1);
            assert_eq!(snapshot.spaces_checked, 0);
            assert_eq!(snapshot.space_memory_mismatches, 0);
            assert_eq!(snapshot.space_tombstone_mismatches, 0);
            assert!(snapshot.space_mismatches.is_empty());
            let fixed =
                futures_lite::future::block_on(do_reconcile_cycle(&worker, &fx.ctx)).unwrap();
            assert_eq!(fixed, 0);
            assert_eq!(read_space(&fx.metadata, namespace, space), expected);
        }
        assert!(worker.cursor.lock().is_none());

        let mut config = worker.config.clone();
        config.batch_size = 4;
        let worker = worker.with_config(config);
        let fixed = futures_lite::future::block_on(do_reconcile_cycle(&worker, &fx.ctx)).unwrap();
        assert_eq!(fixed, 1);
        let actual = read_space(&fx.metadata, namespace, space);
        assert_eq!(actual.memory_count, 2);
        assert_eq!(actual.tombstone_count, 1);
    }

    #[test]
    fn runtime_limited_walk_does_not_write_space_counters() {
        let fx = fixture();
        let namespace = NamespaceId::SYSTEM;
        let space = SpaceId::default();
        let expected = seed_space(&fx.metadata, namespace, space, 99, 99);
        seed_space_memory(&fx.metadata, 100, namespace, space, true);
        seed_space_memory(&fx.metadata, 101, namespace, space, false);
        let mut config = WorkerConfig::defaults_for(WorkerKind::CounterReconcile);
        config.batch_size = 4096;
        config.max_runtime = Duration::ZERO;
        let worker = CounterReconcileWorker::new().with_config(config);

        let snapshot =
            collect_mismatches(&fx.metadata, None, &worker.config, &Instant::now()).unwrap();
        assert!(!snapshot.scanned_to_end);
        assert_eq!(snapshot.spaces_checked, 0);
        assert!(snapshot.space_mismatches.is_empty());
        let fixed = futures_lite::future::block_on(do_reconcile_cycle(&worker, &fx.ctx)).unwrap();
        assert_eq!(fixed, 0);
        assert_eq!(read_space(&fx.metadata, namespace, space), expected);
    }

    #[test]
    fn space_counts_are_scoped_by_both_namespace_and_space() {
        let fx = fixture();
        let (namespace_a, namespace_b) = brain_ops::test_support::two_namespaces(&fx.metadata);
        let space_a = SpaceId::default();
        let space_b: SpaceId = [7; 16].into();
        seed_space(&fx.metadata, namespace_a, space_a, 99, 99);
        seed_space(&fx.metadata, namespace_a, space_b, 99, 99);
        seed_space(&fx.metadata, namespace_b, space_a, 99, 99);
        seed_space_memory(&fx.metadata, 100, namespace_a, space_a, true);
        seed_space_memory(&fx.metadata, 101, namespace_a, space_b, false);
        seed_space_memory(&fx.metadata, 102, namespace_b, space_a, true);
        seed_space_memory(&fx.metadata, 103, namespace_b, space_a, false);
        let worker = space_worker();

        let fixed = futures_lite::future::block_on(do_reconcile_cycle(&worker, &fx.ctx)).unwrap();
        assert_eq!(fixed, 3);
        for (namespace, space, live, tombstoned) in [
            (namespace_a, space_a, 1, 0),
            (namespace_a, space_b, 0, 1),
            (namespace_b, space_a, 1, 1),
        ] {
            let actual = read_space(&fx.metadata, namespace, space);
            assert_eq!(actual.memory_count, live);
            assert_eq!(actual.tombstone_count, tombstoned);
        }
    }

    #[test]
    fn reconciles_rows_in_two_namespaces() {
        let fx = fixture();
        let (namespace_a, namespace_b) = brain_ops::test_support::two_namespaces(&fx.metadata);
        let a = seed_drifting_memory(&fx.metadata, 100, namespace_a);
        let b = seed_drifting_memory(&fx.metadata, 101, namespace_b);
        let mut config = WorkerConfig::defaults_for(WorkerKind::CounterReconcile);
        config.batch_size = 4096;
        let worker = CounterReconcileWorker::new().with_config(config);

        let fixed = futures_lite::future::block_on(do_reconcile_cycle(&worker, &fx.ctx)).unwrap();
        assert_eq!(fixed, 2);
        let txn = fx.metadata.read_txn().unwrap();
        let table = txn.open_table(MEMORIES_TABLE).unwrap();
        for id in [a, b] {
            let row = table.get(id.to_be_bytes()).unwrap().unwrap().value();
            assert_eq!(row.edges_out_count, 0);
            assert_eq!(row.edges_in_count, 0);
        }
    }
}
