//! Counter reconciliation worker.
//!
//! Walks `MEMORIES_TABLE` and verifies each row's `edges_out_count` /
//! `edges_in_count` against the live edge tables. Drift gets fixed.
//! Drift is expected to be near-zero in normal operation; a non-trivial
//! rate indicates a bug worth investigating.
//!
//! v1 reconciles **only** per-memory edge counts. Other counters
//! (`SessionMetadata.memory_count`, `SpaceMetadata` counters, per-shard
//! cluster totals) lack the v1 plumbing — no SESSIONS_TABLE, no space
//! admin ops, no cluster layer.

use std::future::Future;
use std::pin::Pin;
use std::time::{Duration, Instant};

use brain_core::MemoryId;
use brain_metadata::tables::edge::{list_memory_edges_from, list_memory_edges_to};
use brain_metadata::tables::memory::{MemoryMetadata, MEMORIES_TABLE};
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
        // ── Step A: read txn — collect mismatches (id, true_out,
        //    true_in) for candidates above the cursor. ────────────────
        let snapshot = collect_mismatches(&metadata, start_cursor, &cfg, &started)?;

        // ── Step B: wtxn fixes the rows. ────────────────────────────
        let mut fixed = 0usize;
        if !snapshot.mismatches.is_empty() {
            let wtxn = metadata
                .write_txn()
                .map_err(|e| WorkerError::Ops(format!("reconcile wtxn: {e:?}")))?;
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
                    // Re-check: drift may have been fixed by a writer
                    // between step A and B. Idempotent.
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
            trace!(
                scanned = snapshot.candidates_checked.len(),
                mismatched = snapshot.mismatches.len(),
                fixed,
                drift_rate,
                cycle_ms = started.elapsed().as_millis() as u64,
                "counter reconciliation cycle"
            );
        }
        total_fixed = total_fixed.saturating_add(fixed);
    }
    Ok(total_fixed)
}

struct ReconcileSnapshot {
    candidates_checked: Vec<MemoryId>,
    /// (memory_id, true_edges_out, true_edges_in) for rows whose
    /// stored counts disagree with reality.
    mismatches: Vec<(MemoryId, u32, u32)>,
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

    Ok(ReconcileSnapshot {
        candidates_checked,
        mismatches,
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
