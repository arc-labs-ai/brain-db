//! Counter reconciliation worker.
//!
//! Walks `MEMORIES_TABLE` and verifies each row's `edges_out_count` /
//! `edges_in_count` against the live edge tables. The registry recount runs on
//! the blocking pool, per store, from one snapshot. It covers every space and
//! session row independently of the edge cursor.
//! Drift is expected to be near-zero in normal operation; a non-trivial
//! rate indicates a bug worth investigating.
//!
//! Space session counts and per-shard cluster totals are outside this sweep.

use std::collections::BTreeMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::time::{Duration, Instant};

use brain_core::MemoryId;
use brain_metadata::tables::edge::{list_memory_edges_from, list_memory_edges_to};
use brain_metadata::tables::memory::{MemoryMetadata, MEMORIES_TABLE};
use brain_metadata::tables::session::{session_key, SessionMetadata, SESSIONS_TABLE};
use brain_metadata::tables::space::{space_key, SpaceMetadata, SPACES_TABLE};
use brain_planner::SharedMetadataDb;
use parking_lot::Mutex;
use redb::ReadableTable;
use tracing::{Instrument, Level, Span};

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

    for (namespace_id, metadata) in ctx.ops.executor.stores.sweep_namespaces() {
        let span =
            tracing::info_span!("counter_reconcile_store", namespace_id = namespace_id.raw());
        let fixed = async {
            // Holds the edge-count repair against concurrent edge writes.
            let wtxn = metadata
                .write_txn()
                .map_err(|e| WorkerError::Ops(format!("reconcile wtxn: {e:?}")))?;
            let snapshot = collect_mismatches(&metadata, start_cursor, &cfg, &started)?;

            let mut fixed = 0usize;
            if !snapshot.mismatches.is_empty() {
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
                wtxn.commit()
                    .map_err(|e| WorkerError::Ops(format!("reconcile commit: {e:?}")))?;
            } else {
                drop(wtxn);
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

            let registry_started = Instant::now();
            let store = Arc::clone(&metadata);
            let max_runtime = cfg.max_runtime;
            let span = Span::current();
            let registry = glommio::executor()
                .spawn_blocking(move || span.in_scope(|| plan_registry_repairs(store, max_runtime)))
                .await?;
            let registry_walk_ms = registry_started.elapsed().as_millis() as u64;
            let (spaces_fixed, sessions_fixed) = if registry.complete
                && (!registry.space_mismatches.is_empty()
                    || !registry.session_mismatches.is_empty())
            {
                let wtxn = metadata
                    .write_txn()
                    .map_err(|e| WorkerError::Ops(format!("registry repair wtxn: {e:?}")))?;
                let fixed = apply_registry_repairs(&wtxn, &registry)?;
                wtxn.commit()
                    .map_err(|e| WorkerError::Ops(format!("registry repair commit: {e:?}")))?;
                fixed
            } else {
                (0, 0)
            };

            let summary = StoreReconcile {
                scanned: snapshot.candidates_checked.len(),
                mismatched: snapshot.mismatches.len(),
                fixed,
                registry_complete: registry.complete,
                registry_walk_ms,
                spaces_checked: registry.spaces_checked,
                space_memory_mismatched: registry.space_memory_mismatches,
                space_tombstone_mismatched: registry.space_tombstone_mismatches,
                spaces_fixed,
                sessions_checked: registry.sessions_checked,
                session_memory_mismatched: registry.session_memory_mismatches,
                sessions_fixed,
                cycle_ms: started.elapsed().as_millis() as u64,
            };
            summary.log();
            Ok::<_, WorkerError>(
                fixed
                    .saturating_add(spaces_fixed)
                    .saturating_add(sessions_fixed),
            )
        }
        .instrument(span)
        .await?;
        total_fixed = total_fixed.saturating_add(fixed);
    }
    Ok(total_fixed)
}

struct StoreReconcile {
    scanned: usize,
    mismatched: usize,
    fixed: usize,
    registry_complete: bool,
    registry_walk_ms: u64,
    spaces_checked: usize,
    space_memory_mismatched: usize,
    space_tombstone_mismatched: usize,
    spaces_fixed: usize,
    sessions_checked: usize,
    session_memory_mismatched: usize,
    sessions_fixed: usize,
    cycle_ms: u64,
}

impl StoreReconcile {
    fn log(&self) {
        let space_denominator = self.spaces_checked.max(1) as f32;
        macro_rules! emit {
            ($level:expr) => {
                tracing::event!(
                    $level,
                    scanned = self.scanned,
                    mismatched = self.mismatched,
                    fixed = self.fixed,
                    drift_rate = self.mismatched as f32 / self.scanned.max(1) as f32,
                    registry_complete = self.registry_complete,
                    registry_walk_ms = self.registry_walk_ms,
                    spaces_checked = self.spaces_checked,
                    space_memory_mismatched = self.space_memory_mismatched,
                    space_tombstone_mismatched = self.space_tombstone_mismatched,
                    spaces_fixed = self.spaces_fixed,
                    sessions_checked = self.sessions_checked,
                    session_memory_mismatched = self.session_memory_mismatched,
                    sessions_fixed = self.sessions_fixed,
                    space_memory_drift_rate =
                        self.space_memory_mismatched as f32 / space_denominator,
                    space_tombstone_drift_rate =
                        self.space_tombstone_mismatched as f32 / space_denominator,
                    cycle_ms = self.cycle_ms,
                    "counter reconciliation cycle"
                )
            };
        }
        if !self.registry_complete
            || self.fixed > 0
            || self.spaces_fixed > 0
            || self.sessions_fixed > 0
        {
            emit!(Level::WARN);
        } else {
            emit!(Level::DEBUG);
        }
    }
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

#[derive(Default)]
struct RegistryPlan {
    complete: bool,
    space_mismatches: Vec<([u8; 20], SpaceMetadata, SpaceCounts)>,
    session_mismatches: Vec<([u8; 28], SessionMetadata, u32)>,
    spaces_checked: usize,
    space_memory_mismatches: usize,
    space_tombstone_mismatches: usize,
    sessions_checked: usize,
    session_memory_mismatches: usize,
}

fn plan_registry_repairs(
    metadata: SharedMetadataDb,
    max_runtime: Duration,
) -> Result<RegistryPlan, WorkerError> {
    let started = Instant::now();
    let rtxn = metadata
        .read_txn()
        .map_err(|e| WorkerError::Ops(format!("registry recount rtxn: {e:?}")))?;
    let memories = rtxn
        .open_table(MEMORIES_TABLE)
        .map_err(|e| WorkerError::Ops(format!("open MEMORIES: {e:?}")))?;
    let mut space_counts = BTreeMap::<[u8; 20], SpaceCounts>::new();
    let mut session_counts = BTreeMap::<[u8; 28], u32>::new();

    // Runs on the blocking pool, bounded per store by `max_runtime`.
    // An over-budget store reports an incomplete recount and writes nothing.
    // Resumable recount: task 066.
    for entry in memories
        .iter()
        .map_err(|e| WorkerError::Ops(format!("MEMORIES iter: {e:?}")))?
    {
        if started.elapsed() >= max_runtime {
            return Ok(RegistryPlan::default());
        }
        let (_, value) = entry.map_err(|e| WorkerError::Ops(format!("memory row: {e:?}")))?;
        let meta = value.value();
        let counts = space_counts
            .entry(space_key(meta.namespace_id, meta.space_id_bytes))
            .or_default();
        let session_count = session_counts
            .entry(session_key(
                meta.namespace_id,
                meta.space_id_bytes,
                meta.session_id,
            ))
            .or_default();
        if meta.is_active() {
            counts.live += 1;
            *session_count = session_count.saturating_add(1);
        } else {
            counts.tombstoned += 1;
        }
    }
    if started.elapsed() >= max_runtime {
        return Ok(RegistryPlan::default());
    }

    let mut plan = RegistryPlan::default();
    let spaces = rtxn
        .open_table(SPACES_TABLE)
        .map_err(|e| WorkerError::Ops(format!("open SPACES: {e:?}")))?;
    for entry in spaces
        .iter()
        .map_err(|e| WorkerError::Ops(format!("SPACES iter: {e:?}")))?
    {
        if started.elapsed() >= max_runtime {
            return Ok(RegistryPlan::default());
        }
        let (key, row) = entry.map_err(|e| WorkerError::Ops(format!("space row: {e:?}")))?;
        let key = key.value();
        let row = row.value();
        let counts = space_counts.remove(&key).unwrap_or_default();
        plan.spaces_checked += 1;
        let live_drift = row.memory_count != counts.live;
        let tombstone_drift = row.tombstone_count != counts.tombstoned;
        plan.space_memory_mismatches += usize::from(live_drift);
        plan.space_tombstone_mismatches += usize::from(tombstone_drift);
        if live_drift || tombstone_drift {
            plan.space_mismatches.push((key, row, counts));
        }
    }
    let sessions = rtxn
        .open_table(SESSIONS_TABLE)
        .map_err(|e| WorkerError::Ops(format!("open SESSIONS: {e}")))?;
    for entry in sessions
        .iter()
        .map_err(|e| WorkerError::Ops(format!("SESSIONS iter: {e}")))?
    {
        if started.elapsed() >= max_runtime {
            return Ok(RegistryPlan::default());
        }
        let (key, row) = entry.map_err(|e| WorkerError::Ops(format!("session row: {e}")))?;
        let key = key.value();
        let row = row.value();
        let count = session_counts.remove(&key).unwrap_or_default();
        plan.sessions_checked += 1;
        if row.memory_count != count {
            plan.session_memory_mismatches += 1;
            plan.session_mismatches.push((key, row, count));
        }
    }
    if started.elapsed() >= max_runtime {
        return Ok(RegistryPlan::default());
    }
    plan.complete = true;
    Ok(plan)
}

fn apply_registry_repairs(
    wtxn: &redb::WriteTransaction,
    plan: &RegistryPlan,
) -> Result<(usize, usize), WorkerError> {
    let mut spaces_fixed = 0;
    let mut sessions_fixed = 0;
    if !plan.space_mismatches.is_empty() {
        let mut spaces = wtxn
            .open_table(SPACES_TABLE)
            .map_err(|e| WorkerError::Ops(format!("open SPACES: {e:?}")))?;
        for (key, snapshot_row, counts) in &plan.space_mismatches {
            let row = spaces
                .get(*key)
                .map_err(|e| WorkerError::Ops(format!("space get: {e:?}")))?
                .map(|a| a.value());
            let Some(mut row) = row else { continue };
            if &row != snapshot_row {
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
    if !plan.session_mismatches.is_empty() {
        let mut sessions = wtxn
            .open_table(SESSIONS_TABLE)
            .map_err(|e| WorkerError::Ops(format!("open SESSIONS: {e}")))?;
        for (key, snapshot_row, count) in &plan.session_mismatches {
            let row = sessions
                .get(*key)
                .map_err(|e| WorkerError::Ops(format!("session get: {e}")))?
                .map(|a| a.value());
            let Some(mut row) = row else { continue };
            if &row != snapshot_row {
                continue;
            }
            row.memory_count = *count;
            sessions
                .insert(*key, row)
                .map_err(|e| WorkerError::Ops(format!("session update: {e}")))?;
            sessions_fixed += 1;
        }
    }
    Ok((spaces_fixed, sessions_fixed))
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

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use brain_core::{MemoryId, MemoryKind, NamespaceId, SessionId, SpaceId};
    use brain_embed::{Dispatcher, VECTOR_DIM};
    use brain_metadata::tables::memory::MemoryMetadata;
    use brain_metadata::MetadataDb;
    use std::rc::Rc;

    use std::sync::atomic::AtomicBool;

    fn glommio_run<F, Fut, T>(f: F) -> T
    where
        F: FnOnce() -> Fut + Send + 'static,
        Fut: std::future::Future<Output = T> + 'static,
        T: Send + 'static,
    {
        glommio::LocalExecutorBuilder::default()
            .name("worker-test")
            .spawn(move || async move { f().await })
            .expect("spawn glommio test executor")
            .join()
            .expect("test executor join")
    }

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
        session: SessionId,
    ) -> MemoryId {
        let id = MemoryId::pack(namespace.raw(), slot, 0);
        let mut row = MemoryMetadata::new_active(
            id,
            namespace,
            space,
            session,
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

    fn write_session(metadata: &MetadataDb, key: [u8; 28], row: &SessionMetadata) {
        let txn = metadata.write_txn().unwrap();
        txn.open_table(SESSIONS_TABLE)
            .unwrap()
            .insert(key, row)
            .unwrap();
        txn.commit().unwrap();
    }

    fn read_session(metadata: &MetadataDb, key: [u8; 28]) -> SessionMetadata {
        let txn = metadata.read_txn().unwrap();
        let table = txn.open_table(SESSIONS_TABLE).unwrap();
        table.get(key).unwrap().unwrap().value()
    }

    #[test]
    fn counter_reconcile_corrects_session_memory_count() {
        glommio_run(|| async {
            for (active, expected) in [(true, 1), (false, 0)] {
                let fx = fixture();
                let namespace = NamespaceId::SYSTEM;
                let space = SpaceId::default();
                seed_space_memory(
                    &fx.metadata,
                    100,
                    namespace,
                    space,
                    active,
                    SessionId::DEFAULT,
                );
                let key = session_key(namespace.raw(), space.into(), 0);
                let mut session = SessionMetadata::new(42, Some("test session".into()));
                session.memory_count = 99;
                let txn = fx.metadata.write_txn().unwrap();
                txn.open_table(SESSIONS_TABLE)
                    .unwrap()
                    .insert(key, session.clone())
                    .unwrap();
                txn.commit().unwrap();

                let worker = CounterReconcileWorker::new();
                let fixed = do_reconcile_cycle(&worker, &fx.ctx).await.unwrap();
                assert_eq!(fixed, 1);
                session.memory_count = expected;
                let txn = fx.metadata.read_txn().unwrap();
                let table = txn.open_table(SESSIONS_TABLE).unwrap();
                assert_eq!(table.get(key).unwrap().unwrap().value(), session);
            }
        });
    }

    #[test]
    fn corrects_space_memory_count_down() {
        glommio_run(|| async {
            let fx = fixture();
            let namespace = NamespaceId::SYSTEM;
            let space = SpaceId::default();
            let mut expected = seed_space(&fx.metadata, namespace, space, 99, 0);
            seed_space_memory(
                &fx.metadata,
                100,
                namespace,
                space,
                true,
                SessionId::DEFAULT,
            );
            let worker = CounterReconcileWorker::new();
            let snapshot =
                plan_registry_repairs(Arc::clone(&fx.metadata), worker.config.max_runtime).unwrap();
            assert_eq!(snapshot.space_memory_mismatches, 1);
            assert_eq!(snapshot.space_tombstone_mismatches, 0);

            let fixed = do_reconcile_cycle(&worker, &fx.ctx).await.unwrap();
            assert_eq!(fixed, 1);
            expected.memory_count = 1;
            assert_eq!(read_space(&fx.metadata, namespace, space), expected);
        });
    }

    #[test]
    fn corrects_space_tombstone_count_up() {
        glommio_run(|| async {
            let fx = fixture();
            let namespace = NamespaceId::SYSTEM;
            let space = SpaceId::default();
            let mut expected = seed_space(&fx.metadata, namespace, space, 0, 0);
            seed_space_memory(
                &fx.metadata,
                100,
                namespace,
                space,
                false,
                SessionId::DEFAULT,
            );
            let worker = CounterReconcileWorker::new();
            let snapshot =
                plan_registry_repairs(Arc::clone(&fx.metadata), worker.config.max_runtime).unwrap();
            assert_eq!(snapshot.space_memory_mismatches, 0);
            assert_eq!(snapshot.space_tombstone_mismatches, 1);

            let fixed = do_reconcile_cycle(&worker, &fx.ctx).await.unwrap();
            assert_eq!(fixed, 1);
            expected.tombstone_count = 1;
            assert_eq!(read_space(&fx.metadata, namespace, space), expected);
        });
    }

    #[test]
    fn correct_space_counters_are_untouched_and_report_zero_drift() {
        glommio_run(|| async {
            let fx = fixture();
            let namespace = NamespaceId::SYSTEM;
            let space = SpaceId::default();
            let expected = seed_space(&fx.metadata, namespace, space, 1, 1);
            seed_space_memory(
                &fx.metadata,
                100,
                namespace,
                space,
                true,
                SessionId::DEFAULT,
            );
            seed_space_memory(
                &fx.metadata,
                101,
                namespace,
                space,
                false,
                SessionId::DEFAULT,
            );
            let worker = CounterReconcileWorker::new();
            let snapshot =
                plan_registry_repairs(Arc::clone(&fx.metadata), worker.config.max_runtime).unwrap();
            assert_eq!(snapshot.spaces_checked, 1);
            assert_eq!(snapshot.space_memory_mismatches, 0);
            assert_eq!(snapshot.space_tombstone_mismatches, 0);
            assert!(snapshot.space_mismatches.is_empty());

            let fixed = do_reconcile_cycle(&worker, &fx.ctx).await.unwrap();
            assert_eq!(fixed, 0);
            assert_eq!(read_space(&fx.metadata, namespace, space), expected);
        });
    }

    #[test]
    fn tombstoned_rows_count_only_toward_space_tombstones() {
        glommio_run(|| async {
            let fx = fixture();
            let namespace = NamespaceId::SYSTEM;
            let space = SpaceId::default();
            let mut expected = seed_space(&fx.metadata, namespace, space, 2, 0);
            seed_space_memory(
                &fx.metadata,
                100,
                namespace,
                space,
                true,
                SessionId::DEFAULT,
            );
            seed_space_memory(
                &fx.metadata,
                101,
                namespace,
                space,
                false,
                SessionId::DEFAULT,
            );
            let worker = CounterReconcileWorker::new();

            let fixed = do_reconcile_cycle(&worker, &fx.ctx).await.unwrap();
            assert_eq!(fixed, 1);
            expected.memory_count = 1;
            expected.tombstone_count = 1;
            let actual = read_space(&fx.metadata, namespace, space);
            assert_eq!(actual, expected);
            assert_eq!(actual.rows_scanned(), 2);
        });
    }

    #[test]
    fn registry_recount_repairs_with_production_defaults() {
        glommio_run(|| async {
            let fx = fixture();
            let namespace = NamespaceId::SYSTEM;
            let space = SpaceId::default();
            seed_space(&fx.metadata, namespace, space, 99, 99);
            seed_space_memory(&fx.metadata, 100, namespace, space, true, SessionId(1));
            seed_space_memory(&fx.metadata, 101, namespace, space, false, SessionId(1));
            seed_space_memory(&fx.metadata, 102, namespace, space, true, SessionId(2));
            let mut session = SessionMetadata::new(42, None);
            session.memory_count = 99;
            let keys = [1, 2].map(|id| session_key(namespace.raw(), space.into(), id));
            for key in keys {
                write_session(&fx.metadata, key, &session);
            }

            let worker = CounterReconcileWorker::new();
            let fixed = do_reconcile_cycle(&worker, &fx.ctx).await.unwrap();
            assert_eq!(fixed, 3);
            let actual = read_space(&fx.metadata, namespace, space);
            assert_eq!(actual.memory_count, 2);
            assert_eq!(actual.tombstone_count, 1);
            for key in keys {
                assert_eq!(read_session(&fx.metadata, key).memory_count, 1);
            }
        });
    }

    #[test]
    fn registry_recount_zeroes_rows_with_no_memory_rows() {
        glommio_run(|| async {
            let fx = fixture();
            let namespace = NamespaceId::SYSTEM;
            let empty_space = SpaceId::default();
            let live_space = SpaceId::from([7; 16]);
            seed_space(&fx.metadata, namespace, empty_space, 2, 1);
            seed_space_memory(&fx.metadata, 100, namespace, live_space, true, SessionId(2));

            let empty_key = session_key(namespace.raw(), empty_space.into(), 1);
            let live_key = session_key(namespace.raw(), live_space.into(), 2);
            let mut session = SessionMetadata::new(42, None);
            session.memory_count = 3;
            write_session(&fx.metadata, empty_key, &session);
            session.memory_count = 1;
            write_session(&fx.metadata, live_key, &session);

            let worker = CounterReconcileWorker::new();
            let fixed = do_reconcile_cycle(&worker, &fx.ctx).await.unwrap();
            assert_eq!(fixed, 2);
            let space = read_space(&fx.metadata, namespace, empty_space);
            assert_eq!((space.memory_count, space.tombstone_count), (0, 0));
            assert_eq!(read_session(&fx.metadata, empty_key).memory_count, 0);
            assert_eq!(read_session(&fx.metadata, live_key), session);

            let wtxn = fx.metadata.write_txn().unwrap();
            assert!(brain_metadata::registry::session_delete_registry(
                &wtxn,
                namespace.raw(),
                empty_space.into(),
                1
            )
            .unwrap());
            wtxn.commit().unwrap();
            let rtxn = fx.metadata.read_txn().unwrap();
            let sessions = rtxn.open_table(SESSIONS_TABLE).unwrap();
            assert!(sessions.get(empty_key).unwrap().is_none());
        });
    }

    #[test]
    fn registry_repair_skips_a_row_changed_since_the_snapshot() {
        let fx = fixture();
        let namespace = NamespaceId::SYSTEM;
        let space = SpaceId::default();
        seed_space(&fx.metadata, namespace, space, 99, 99);
        seed_space_memory(&fx.metadata, 100, namespace, space, true, SessionId(1));
        seed_space_memory(&fx.metadata, 101, namespace, space, true, SessionId(2));
        let mut session = SessionMetadata::new(42, None);
        session.memory_count = 99;
        let [changed, unchanged] = [1, 2].map(|id| session_key(namespace.raw(), space.into(), id));
        write_session(&fx.metadata, changed, &session);
        write_session(&fx.metadata, unchanged, &session);

        let worker = CounterReconcileWorker::new();
        let plan =
            plan_registry_repairs(Arc::clone(&fx.metadata), worker.config.max_runtime).unwrap();
        assert!(plan.complete);
        assert_eq!(plan.session_memory_mismatches, 2);
        session.title = Some("updated session".into());
        write_session(&fx.metadata, changed, &session);

        let wtxn = fx.metadata.write_txn().unwrap();
        assert_eq!(apply_registry_repairs(&wtxn, &plan).unwrap(), (1, 1));
        wtxn.commit().unwrap();
        assert_eq!(read_session(&fx.metadata, changed), session);
        assert_eq!(read_session(&fx.metadata, unchanged).memory_count, 1);
        let space = read_space(&fx.metadata, namespace, space);
        assert_eq!((space.memory_count, space.tombstone_count), (2, 0));
    }

    #[test]
    fn runtime_limited_walk_does_not_write_space_counters() {
        glommio_run(|| async {
            let fx = fixture();
            let namespace = NamespaceId::SYSTEM;
            let space = SpaceId::default();
            let expected = seed_space(&fx.metadata, namespace, space, 99, 99);
            seed_space_memory(
                &fx.metadata,
                100,
                namespace,
                space,
                true,
                SessionId::DEFAULT,
            );
            seed_space_memory(
                &fx.metadata,
                101,
                namespace,
                space,
                false,
                SessionId::DEFAULT,
            );
            let mut config = WorkerConfig::defaults_for(WorkerKind::CounterReconcile);
            config.max_runtime = Duration::ZERO;
            let worker = CounterReconcileWorker::new().with_config(config);

            let snapshot =
                plan_registry_repairs(Arc::clone(&fx.metadata), worker.config.max_runtime).unwrap();
            assert!(!snapshot.complete);
            assert_eq!(snapshot.spaces_checked, 0);
            assert!(snapshot.space_mismatches.is_empty());
            let fixed = do_reconcile_cycle(&worker, &fx.ctx).await.unwrap();
            assert_eq!(fixed, 0);
            assert_eq!(read_space(&fx.metadata, namespace, space), expected);
        });
    }

    #[test]
    fn space_counts_are_scoped_by_both_namespace_and_space() {
        glommio_run(|| async {
            let fx = fixture();
            let (namespace_a, namespace_b) = brain_ops::test_support::two_namespaces(&fx.metadata);
            let space_a = SpaceId::default();
            let space_b: SpaceId = [7; 16].into();
            seed_space(&fx.metadata, namespace_a, space_a, 99, 99);
            seed_space(&fx.metadata, namespace_a, space_b, 99, 99);
            seed_space(&fx.metadata, namespace_b, space_a, 99, 99);
            seed_space_memory(
                &fx.metadata,
                100,
                namespace_a,
                space_a,
                true,
                SessionId::DEFAULT,
            );
            seed_space_memory(
                &fx.metadata,
                101,
                namespace_a,
                space_b,
                false,
                SessionId::DEFAULT,
            );
            seed_space_memory(
                &fx.metadata,
                102,
                namespace_b,
                space_a,
                true,
                SessionId::DEFAULT,
            );
            seed_space_memory(
                &fx.metadata,
                103,
                namespace_b,
                space_a,
                false,
                SessionId::DEFAULT,
            );
            let worker = CounterReconcileWorker::new();

            let fixed = do_reconcile_cycle(&worker, &fx.ctx).await.unwrap();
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
        });
    }

    #[test]
    fn reconciles_rows_in_two_namespaces() {
        glommio_run(|| async {
            let fx = fixture();
            let (namespace_a, namespace_b) = brain_ops::test_support::two_namespaces(&fx.metadata);
            let a = seed_drifting_memory(&fx.metadata, 100, namespace_a);
            let b = seed_drifting_memory(&fx.metadata, 101, namespace_b);
            let mut config = WorkerConfig::defaults_for(WorkerKind::CounterReconcile);
            config.batch_size = 4096;
            let worker = CounterReconcileWorker::new().with_config(config);

            let fixed = do_reconcile_cycle(&worker, &fx.ctx).await.unwrap();
            assert_eq!(fixed, 2);
            let txn = fx.metadata.read_txn().unwrap();
            let table = txn.open_table(MEMORIES_TABLE).unwrap();
            for id in [a, b] {
                let row = table.get(id.to_be_bytes()).unwrap().unwrap().value();
                assert_eq!(row.edges_out_count, 0);
                assert_eq!(row.edges_in_count, 0);
            }
        });
    }
}
