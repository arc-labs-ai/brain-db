//! Counter reconciliation worker.
//!
//! Walks `MEMORIES_TABLE` and verifies each row's `edges_out_count` /
//! `edges_in_count` against the live edge tables. Both walks plan repairs on
//! the blocking pool. Each registry chunk covers complete space or session
//! counts from a single snapshot.
//! Drift is expected to be near-zero in normal operation; a non-trivial
//! rate indicates a bug worth investigating.
//!
//! Space session counts and per-shard cluster totals are outside this sweep.

use std::collections::{HashMap, HashSet};
use std::future::Future;
use std::ops::Bound::{Excluded, Unbounded};
use std::pin::Pin;
use std::sync::Arc;
use std::time::{Duration, Instant};

use brain_core::{MemoryId, NamespaceId};
use brain_metadata::tables::counter_reconcile_cursor;
use brain_metadata::tables::edge::{list_memory_edges_from, list_memory_edges_to};
use brain_metadata::tables::memory::{MemoryMetadata, MEMORIES_BY_SCOPE_TABLE, MEMORIES_TABLE};
use brain_metadata::tables::session::{session_key, SessionMetadata, SESSIONS_TABLE};
use brain_metadata::tables::space::{SpaceMetadata, SPACES_TABLE};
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
    registry_cursors: Mutex<HashMap<NamespaceId, RegistryCursor>>,
}

impl CounterReconcileWorker {
    #[must_use]
    pub fn new() -> Self {
        Self {
            config: WorkerConfig::defaults_for(WorkerKind::CounterReconcile),
            registry_cursors: Mutex::new(HashMap::new()),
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
    reconcile_until_shutdown(worker, ctx, || ctx.is_shutdown()).await
}

async fn reconcile_until_shutdown(
    worker: &CounterReconcileWorker,
    ctx: &WorkerContext,
    is_shutdown: impl Fn() -> bool,
) -> Result<usize, WorkerError> {
    let cfg = worker.config.clone();
    if cfg.batch_size == 0 {
        return Ok(0);
    }
    let mut total_fixed = 0usize;
    let stores = ctx.ops.executor.stores.sweep_namespaces();
    {
        let open: HashSet<_> = stores.iter().map(|(id, _)| *id).collect();
        worker
            .registry_cursors
            .lock()
            .retain(|id, _| open.contains(id));
    }

    for (namespace_id, metadata) in stores {
        if is_shutdown() {
            break;
        }
        let span =
            tracing::info_span!("counter_reconcile_store", namespace_id = namespace_id.raw());
        let fixed = async {
            let started = Instant::now();
            let deadline = started + cfg.max_runtime;
            let mut registry_cursor = worker.registry_cursors.lock().get(&namespace_id).copied();
            let mut summary = StoreReconcile::default();

            while !is_shutdown() {
                let store = Arc::clone(&metadata);
                let remaining = cfg.batch_size - summary.scanned;
                let span = Span::current();
                let (edge_cursor, snapshot) = glommio::executor()
                    .spawn_blocking(move || {
                        span.in_scope(|| {
                            let rtxn = store
                                .read_txn()
                                .map_err(|e| WorkerError::Ops(format!("reconcile rtxn: {e}")))?;
                            let cursor = counter_reconcile_cursor::read(&rtxn)
                                .map_err(|e| WorkerError::Ops(format!("read edge cursor: {e}")))?;
                            let snapshot = collect_mismatches(&rtxn, cursor, remaining, deadline)?;
                            Ok::<_, WorkerError>((cursor, snapshot))
                        })
                    })
                    .await?;
                if edge_cursor != snapshot.next || !snapshot.mismatches.is_empty() {
                    let wtxn = metadata
                        .write_txn()
                        .map_err(|e| WorkerError::Ops(format!("reconcile wtxn: {e}")))?;
                    let fixed = apply_edge_repairs(&wtxn, &snapshot)?;
                    counter_reconcile_cursor::write(&wtxn, snapshot.next)
                        .map_err(|e| WorkerError::Ops(format!("write edge cursor: {e}")))?;
                    wtxn.commit()
                        .map_err(|e| WorkerError::Ops(format!("reconcile commit: {e}")))?;
                    summary.fixed += fixed;
                }
                summary.scanned += snapshot.scanned;
                summary.mismatched += snapshot.mismatches.len();
                if snapshot.next.is_none()
                    || summary.scanned >= cfg.batch_size
                    || Instant::now() >= deadline
                {
                    break;
                }
            }

            let mut registry_plan_with_queue = Duration::ZERO;
            while !is_shutdown() {
                let store = Arc::clone(&metadata);
                let span = Span::current();
                let registry_started = Instant::now();
                let registry = glommio::executor()
                    .spawn_blocking(move || {
                        span.in_scope(|| plan_registry_repairs(&store, registry_cursor, deadline))
                    })
                    .await?;
                registry_plan_with_queue += registry_started.elapsed();
                let applied = commit_registry_repairs(&metadata, &registry, &is_shutdown).await?;
                summary.spaces_fixed += applied.spaces_fixed;
                summary.sessions_fixed += applied.sessions_fixed;
                summary.spaces_checked += registry.spaces_checked;
                summary.space_memory_mismatched += registry.space_memory_mismatches;
                summary.space_tombstone_mismatched += registry.space_tombstone_mismatches;
                summary.sessions_checked += registry.sessions_checked;
                summary.session_memory_mismatched += registry.session_memory_mismatches;
                if !applied.complete {
                    break;
                }
                registry_cursor = registry.next;
                worker.set_registry_cursor(namespace_id, registry_cursor);
                if registry_cursor.is_none() {
                    summary.registry_complete = true;
                    break;
                }
                if Instant::now() >= deadline {
                    break;
                }
            }

            summary.registry_plan_with_queue_ms = registry_plan_with_queue.as_millis() as u64;
            summary.cycle_ms = started.elapsed().as_millis() as u64;
            summary.log();
            Ok::<_, WorkerError>(
                summary
                    .fixed
                    .saturating_add(summary.spaces_fixed)
                    .saturating_add(summary.sessions_fixed),
            )
        }
        .instrument(span)
        .await?;
        total_fixed = total_fixed.saturating_add(fixed);
    }
    Ok(total_fixed)
}

#[derive(Default)]
struct StoreReconcile {
    scanned: usize,
    mismatched: usize,
    fixed: usize,
    registry_complete: bool,
    registry_plan_with_queue_ms: u64,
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
                    registry_plan_with_queue_ms = self.registry_plan_with_queue_ms,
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
        if self.fixed > 0 || self.spaces_fixed > 0 || self.sessions_fixed > 0 {
            emit!(Level::WARN);
        } else {
            emit!(Level::DEBUG);
        }
    }
}

/// Maximum rows staged in one repair transaction.
const REPAIR_BATCH_LIMIT: usize = 256;

/// Maximum sessions counted by one registry plan in one snapshot.
const SESSION_RECOUNT_LIMIT: usize = 4_096;

impl CounterReconcileWorker {
    fn set_registry_cursor(&self, namespace: NamespaceId, cursor: Option<RegistryCursor>) {
        let mut cursors = self.registry_cursors.lock();
        if let Some(cursor) = cursor {
            cursors.insert(namespace, cursor);
        } else {
            cursors.remove(&namespace);
        }
    }
}

#[derive(PartialEq, Eq)]
struct EdgeCounts {
    outgoing: u32,
    incoming: u32,
}

struct EdgeRepair {
    id: MemoryId,
    stored: EdgeCounts,
    actual: EdgeCounts,
}

struct ReconcileSnapshot {
    scanned: usize,
    mismatches: Vec<EdgeRepair>,
    next: Option<MemoryId>,
}

fn collect_mismatches(
    rtxn: &redb::ReadTransaction,
    cursor: Option<MemoryId>,
    remaining: usize,
    deadline: Instant,
) -> Result<ReconcileSnapshot, WorkerError> {
    let memories = rtxn
        .open_table(MEMORIES_TABLE)
        .map_err(|e| WorkerError::Ops(format!("open MEMORIES: {e}")))?;
    let mut snapshot = ReconcileSnapshot {
        scanned: 0,
        mismatches: Vec::new(),
        next: cursor,
    };
    let lower = cursor.map_or(Unbounded, |id| Excluded(id.to_be_bytes()));

    for entry in memories
        .range((lower, Unbounded))
        .map_err(|e| WorkerError::Ops(format!("MEMORIES range: {e}")))?
    {
        if snapshot.scanned >= remaining
            || snapshot.mismatches.len() >= REPAIR_BATCH_LIMIT
            || (snapshot.scanned > 0 && Instant::now() >= deadline)
        {
            return Ok(snapshot);
        }
        let (key, value) = entry.map_err(|e| WorkerError::Ops(format!("memory row: {e}")))?;
        let id = MemoryId::from_be_bytes(key.value());
        let meta = value.value();
        let out = list_memory_edges_from(rtxn, id, None, 1)
            .map_err(|e| WorkerError::Ops(format!("edge from scan: {e}")))?
            .total;
        let incoming = list_memory_edges_to(rtxn, id, None, 1)
            .map_err(|e| WorkerError::Ops(format!("edge to scan: {e}")))?
            .total;
        let stored = EdgeCounts {
            outgoing: meta.edges_out_count,
            incoming: meta.edges_in_count,
        };
        let actual = EdgeCounts {
            outgoing: u32::try_from(out).unwrap_or(u32::MAX),
            incoming: u32::try_from(incoming).unwrap_or(u32::MAX),
        };
        if stored != actual {
            snapshot.mismatches.push(EdgeRepair { id, stored, actual });
        }
        snapshot.scanned += 1;
        snapshot.next = Some(id);
    }

    snapshot.next = None;
    Ok(snapshot)
}

fn apply_edge_repairs(
    wtxn: &redb::WriteTransaction,
    snapshot: &ReconcileSnapshot,
) -> Result<usize, WorkerError> {
    let mut memories = wtxn
        .open_table(MEMORIES_TABLE)
        .map_err(|e| WorkerError::Ops(format!("open MEMORIES: {e}")))?;
    let mut fixed = 0;
    for repair in &snapshot.mismatches {
        let key = repair.id.to_be_bytes();
        let row = memories
            .get(key)
            .map_err(|e| WorkerError::Ops(format!("memory get: {e}")))?
            .map(|a| a.value());
        let Some(mut row) = row else { continue };
        if row.edges_out_count != repair.stored.outgoing
            || row.edges_in_count != repair.stored.incoming
        {
            continue;
        }
        row.edges_out_count = repair.actual.outgoing;
        row.edges_in_count = repair.actual.incoming;
        memories
            .insert(key, row)
            .map_err(|e| WorkerError::Ops(format!("memory update: {e}")))?;
        fixed += 1;
    }
    Ok(fixed)
}

#[derive(Default)]
struct SpaceCounts {
    live: u64,
    tombstoned: u64,
}

#[derive(Clone, Copy)]
enum RegistryCursor {
    AfterSpace([u8; 20]),
    AfterSession([u8; 28]),
    StartSessions,
}

type SpaceRepair = ([u8; 20], SpaceMetadata, SpaceCounts);
type SessionRepair = ([u8; 28], SessionMetadata, u32);

#[derive(Default)]
struct RegistryPlan {
    next: Option<RegistryCursor>,
    space_mismatches: Vec<SpaceRepair>,
    session_mismatches: Vec<SessionRepair>,
    spaces_checked: usize,
    space_memory_mismatches: usize,
    space_tombstone_mismatches: usize,
    sessions_checked: usize,
    session_memory_mismatches: usize,
}

impl RegistryPlan {
    fn deadline_reached(&self, deadline: Instant) -> bool {
        (self.spaces_checked > 0 || self.sessions_checked > 0) && Instant::now() >= deadline
    }
}

fn plan_registry_repairs(
    metadata: &SharedMetadataDb,
    cursor: Option<RegistryCursor>,
    deadline: Instant,
) -> Result<RegistryPlan, WorkerError> {
    let rtxn = metadata
        .read_txn()
        .map_err(|e| WorkerError::Ops(format!("registry recount rtxn: {e}")))?;
    let memories = rtxn
        .open_table(MEMORIES_TABLE)
        .map_err(|e| WorkerError::Ops(format!("open MEMORIES: {e}")))?;
    let membership = rtxn
        .open_table(MEMORIES_BY_SCOPE_TABLE)
        .map_err(|e| WorkerError::Ops(format!("open MEMORIES_BY_SCOPE: {e}")))?;

    let visit_scope = |scope: [u8; 20],
                       visit: &mut dyn FnMut(MemoryMetadata)|
     -> Result<(), WorkerError> {
        let namespace = u32::from_be_bytes(scope[..4].try_into().unwrap());
        let space: [u8; 16] = scope[4..].try_into().unwrap();
        for entry in membership
            .range((namespace, space, [0; 16])..=(namespace, space, [u8::MAX; 16]))
            .map_err(|e| WorkerError::Ops(format!("membership range: {e}")))?
        {
            let (key, _) = entry.map_err(|e| WorkerError::Ops(format!("membership row: {e}")))?;
            if let Some(row) = memories
                .get(key.value().2)
                .map_err(|e| WorkerError::Ops(format!("memory get: {e}")))?
            {
                visit(row.value());
            }
        }
        Ok(())
    };

    let mut plan = RegistryPlan {
        next: cursor,
        ..RegistryPlan::default()
    };
    let space_start = match cursor {
        None => Some(Unbounded),
        Some(RegistryCursor::AfterSpace(key)) => Some(Excluded(key)),
        _ => None,
    };
    if let Some(lower) = space_start {
        let spaces = rtxn
            .open_table(SPACES_TABLE)
            .map_err(|e| WorkerError::Ops(format!("open SPACES: {e}")))?;
        for entry in spaces
            .range((lower, Unbounded))
            .map_err(|e| WorkerError::Ops(format!("SPACES range: {e}")))?
        {
            if plan.spaces_checked >= REPAIR_BATCH_LIMIT || plan.deadline_reached(deadline) {
                return Ok(plan);
            }
            let (key, row) = entry.map_err(|e| WorkerError::Ops(format!("space row: {e}")))?;
            let key = key.value();
            let row = row.value();
            let mut counts = SpaceCounts::default();
            visit_scope(key, &mut |row| {
                if row.is_active() {
                    counts.live += 1;
                } else {
                    counts.tombstoned += 1;
                }
            })?;
            plan.spaces_checked += 1;
            let live_drift = row.memory_count != counts.live;
            let tombstone_drift = row.tombstone_count != counts.tombstoned;
            plan.space_memory_mismatches += usize::from(live_drift);
            plan.space_tombstone_mismatches += usize::from(tombstone_drift);
            if live_drift || tombstone_drift {
                plan.space_mismatches.push((key, row, counts));
            }
            plan.next = Some(RegistryCursor::AfterSpace(key));
        }
        plan.next = Some(RegistryCursor::StartSessions);
    }

    let lower = match cursor {
        Some(RegistryCursor::AfterSession(key)) => Excluded(key),
        _ => Unbounded,
    };
    let sessions = rtxn
        .open_table(SESSIONS_TABLE)
        .map_err(|e| WorkerError::Ops(format!("open SESSIONS: {e}")))?;
    let mut sessions = sessions
        .range((lower, Unbounded))
        .map_err(|e| WorkerError::Ops(format!("SESSIONS range: {e}")))?
        .peekable();
    let mut batch = Vec::new();
    while let Some(entry) = sessions.next() {
        if plan.sessions_checked >= SESSION_RECOUNT_LIMIT || plan.deadline_reached(deadline) {
            return Ok(plan);
        }
        let (key, row) = entry.map_err(|e| WorkerError::Ops(format!("session row: {e}")))?;
        let key = key.value();
        let scope: [u8; 20] = key[..20].try_into().unwrap();
        batch.push((key, row.value(), 0_u32));
        let remaining = SESSION_RECOUNT_LIMIT - plan.sessions_checked;
        while batch.len() < remaining && Instant::now() < deadline {
            let Some(Ok((key, _))) = sessions.peek() else {
                break;
            };
            if key.value()[..20] != scope {
                break;
            }
            let (key, row) = sessions
                .next()
                .expect("peeked session exists")
                .map_err(|e| WorkerError::Ops(format!("session row: {e}")))?;
            batch.push((key.value(), row.value(), 0));
        }
        // Every repair uses a complete scope count from the same snapshot.
        visit_scope(scope, &mut |row| {
            if row.is_active() {
                let key = session_key(row.namespace_id, row.space_id_bytes, row.session_id);
                if let Ok(index) = batch.binary_search_by_key(&key, |(key, _, _)| *key) {
                    let count = &mut batch[index].2;
                    *count = count.saturating_add(1);
                }
            }
        })?;
        plan.sessions_checked += batch.len();
        for (key, row, count) in batch.drain(..) {
            if row.memory_count != count {
                plan.session_memory_mismatches += 1;
                plan.session_mismatches.push((key, row, count));
            }
            plan.next = Some(RegistryCursor::AfterSession(key));
        }
    }
    plan.next = None;
    Ok(plan)
}

struct RegistryApplied {
    spaces_fixed: usize,
    sessions_fixed: usize,
    complete: bool,
}

/// Applies the plan in transactions of at most `REPAIR_BATCH_LIMIT` rows.
/// Gives the reactor a chance to yield between transactions and stops before the
/// next transaction on shutdown.
async fn commit_registry_repairs(
    metadata: &SharedMetadataDb,
    plan: &RegistryPlan,
    is_shutdown: &impl Fn() -> bool,
) -> Result<RegistryApplied, WorkerError> {
    let mut spaces = plan.space_mismatches.as_slice();
    let mut sessions = plan.session_mismatches.as_slice();
    let mut applied = RegistryApplied {
        spaces_fixed: 0,
        sessions_fixed: 0,
        complete: false,
    };
    let mut transactions = 0;
    while !spaces.is_empty() || !sessions.is_empty() {
        if transactions > 0 {
            glommio::executor().yield_if_needed().await;
            if is_shutdown() {
                return Ok(applied);
            }
        }
        let session_count = sessions.len().min(REPAIR_BATCH_LIMIT - spaces.len());
        let (batch, remaining) = sessions.split_at(session_count);
        let wtxn = metadata
            .write_txn()
            .map_err(|e| WorkerError::Ops(format!("registry repair wtxn: {e}")))?;
        let fixed = apply_registry_repairs(&wtxn, spaces, batch)?;
        if fixed != (0, 0) {
            wtxn.commit()
                .map_err(|e| WorkerError::Ops(format!("registry repair commit: {e}")))?;
        }
        applied.spaces_fixed += fixed.0;
        applied.sessions_fixed += fixed.1;
        transactions += 1;
        spaces = &[];
        sessions = remaining;
    }
    applied.complete = true;
    Ok(applied)
}

fn apply_registry_repairs(
    wtxn: &redb::WriteTransaction,
    space_repairs: &[SpaceRepair],
    session_repairs: &[SessionRepair],
) -> Result<(usize, usize), WorkerError> {
    let mut spaces_fixed = 0;
    let mut sessions_fixed = 0;
    if !space_repairs.is_empty() {
        let mut spaces = wtxn
            .open_table(SPACES_TABLE)
            .map_err(|e| WorkerError::Ops(format!("open SPACES: {e:?}")))?;
        for (key, snapshot_row, counts) in space_repairs {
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
    if !session_repairs.is_empty() {
        let mut sessions = wtxn
            .open_table(SESSIONS_TABLE)
            .map_err(|e| WorkerError::Ops(format!("open SESSIONS: {e}")))?;
        for (key, snapshot_row, count) in session_repairs {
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

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use brain_core::{MemoryId, MemoryKind, NamespaceId, SessionId, SpaceId};
    use brain_embed::{Dispatcher, VECTOR_DIM};
    use brain_metadata::tables::memory::memory_scope_index_put;
    use brain_metadata::tables::space::space_key;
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

        let fx = crate::test_support::shard_fixture_with_open_stores(dir.path(), dispatcher, 3);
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
        memory_scope_index_put(&txn, namespace.raw(), space.into(), id.to_be_bytes()).unwrap();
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
        let guard = table.get(key).unwrap().unwrap();
        guard.value()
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
            let snapshot = plan_registry_repairs(
                &fx.metadata,
                None,
                Instant::now() + worker.config.max_runtime,
            )
            .unwrap();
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
            let snapshot = plan_registry_repairs(
                &fx.metadata,
                None,
                Instant::now() + worker.config.max_runtime,
            )
            .unwrap();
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
            let snapshot = plan_registry_repairs(
                &fx.metadata,
                None,
                Instant::now() + worker.config.max_runtime,
            )
            .unwrap();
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
            assert!(brain_metadata::registry::remove_drained_session(
                &wtxn,
                brain_metadata::RowScope::new(namespace, empty_space),
                SessionId(1),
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
        glommio_run(|| async {
            let fx = fixture();
            let namespace = NamespaceId::SYSTEM;
            let space = SpaceId::default();
            seed_space(&fx.metadata, namespace, space, 99, 99);
            seed_space_memory(&fx.metadata, 100, namespace, space, true, SessionId(1));
            seed_space_memory(&fx.metadata, 101, namespace, space, true, SessionId(2));
            let mut session = SessionMetadata::new(42, None);
            session.memory_count = 99;
            let [changed, unchanged] =
                [1, 2].map(|id| session_key(namespace.raw(), space.into(), id));
            write_session(&fx.metadata, changed, &session);
            write_session(&fx.metadata, unchanged, &session);

            let worker = CounterReconcileWorker::new();
            let plan = plan_registry_repairs(
                &fx.metadata,
                None,
                Instant::now() + worker.config.max_runtime,
            )
            .unwrap();
            assert!(plan.next.is_none());
            assert_eq!(plan.session_memory_mismatches, 2);
            session.title = Some("updated session".into());
            write_session(&fx.metadata, changed, &session);

            let applied = commit_registry_repairs(&fx.metadata, &plan, &|| false)
                .await
                .unwrap();
            assert_eq!((applied.spaces_fixed, applied.sessions_fixed), (1, 1));
            assert_eq!(read_session(&fx.metadata, changed), session);
            assert_eq!(read_session(&fx.metadata, unchanged).memory_count, 1);
            let space = read_space(&fx.metadata, namespace, space);
            assert_eq!((space.memory_count, space.tombstone_count), (2, 0));
        });
    }

    #[test]
    fn exhausted_budget_still_repairs_one_edge_row_and_one_registry_scope() {
        glommio_run(|| async {
            let fx = fixture();
            let namespace = NamespaceId::SYSTEM;
            let space = SpaceId::default();
            seed_space(&fx.metadata, namespace, space, 99, 0);
            let ids = [100, 101].map(|slot| seed_drifting_memory(&fx.metadata, slot, namespace));
            let mut config = WorkerConfig::defaults_for(WorkerKind::CounterReconcile);
            config.max_runtime = Duration::ZERO;
            let worker = CounterReconcileWorker::new().with_config(config);

            assert_eq!(do_reconcile_cycle(&worker, &fx.ctx).await.unwrap(), 2);
            assert_eq!(read_space(&fx.metadata, namespace, space).memory_count, 0);
            let txn = fx.metadata.read_txn().unwrap();
            let table = txn.open_table(MEMORIES_TABLE).unwrap();
            for (id, expected) in ids.into_iter().zip([0, 1]) {
                let row = table.get(id.to_be_bytes()).unwrap().unwrap().value();
                assert_eq!(
                    (row.edges_out_count, row.edges_in_count),
                    (expected, expected)
                );
            }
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
    fn edge_cursors_advance_independently_for_two_stores() {
        glommio_run(|| async {
            let fx = fixture();
            let stores = &fx.ctx.ops.executor.stores;
            let (a, b) = brain_ops::test_support::two_namespaces(stores.shared());
            let mut config = WorkerConfig::defaults_for(WorkerKind::CounterReconcile);
            config.batch_size = 1;
            let worker = CounterReconcileWorker::new().with_config(config);
            let stores_and_ids = [(a, 10), (b, 100)].map(|(namespace, slot)| {
                let store = stores.get(namespace).unwrap();
                let ids =
                    [slot, slot + 1].map(|slot| seed_drifting_memory(&store, slot, namespace));
                (namespace, store, ids)
            });

            assert_eq!(do_reconcile_cycle(&worker, &fx.ctx).await.unwrap(), 2);
            for (_, store, [first, second]) in &stores_and_ids {
                let txn = store.read_txn().unwrap();
                assert_eq!(counter_reconcile_cursor::read(&txn).unwrap(), Some(*first));
                let table = txn.open_table(MEMORIES_TABLE).unwrap();
                assert_eq!(
                    table
                        .get(first.to_be_bytes())
                        .unwrap()
                        .unwrap()
                        .value()
                        .edges_out_count,
                    0
                );
                assert_eq!(
                    table
                        .get(second.to_be_bytes())
                        .unwrap()
                        .unwrap()
                        .value()
                        .edges_out_count,
                    1
                );
            }
            assert_eq!(do_reconcile_cycle(&worker, &fx.ctx).await.unwrap(), 2);
            for (_, store, [_, second]) in &stores_and_ids {
                let txn = store.read_txn().unwrap();
                assert_eq!(counter_reconcile_cursor::read(&txn).unwrap(), None);
                let table = txn.open_table(MEMORIES_TABLE).unwrap();
                assert_eq!(
                    table
                        .get(second.to_be_bytes())
                        .unwrap()
                        .unwrap()
                        .value()
                        .edges_out_count,
                    0
                );
            }
        });
    }

    #[test]
    fn edge_planning_snapshot_allows_a_writer_and_apply_preserves_its_counts() {
        use brain_core::{EdgeKind, EdgeKindRef, NodeRef};
        use brain_metadata::tables::edge::{
            derived_by, link, origin, zero_disambiguator, EdgeData, EDGES_REVERSE_TABLE,
            EDGES_TABLE,
        };

        let fx = fixture();
        let src = seed_drifting_memory(&fx.metadata, 100, NamespaceId::SYSTEM);
        let dst = seed_space_memory(
            &fx.metadata,
            101,
            NamespaceId::SYSTEM,
            SpaceId::default(),
            true,
            SessionId::DEFAULT,
        );
        let read = fx.metadata.read_txn().unwrap();
        let config = WorkerConfig::defaults_for(WorkerKind::CounterReconcile);
        let plan = collect_mismatches(
            &read,
            None,
            config.batch_size,
            Instant::now() + config.max_runtime,
        )
        .unwrap();
        assert_eq!(plan.mismatches.len(), 1);
        assert_eq!(plan.mismatches[0].id, src);

        let (committed, wait_for_commit) = std::sync::mpsc::channel();
        let store = Arc::clone(&fx.metadata);
        let writer = std::thread::spawn(move || {
            let txn = store.write_txn().unwrap();
            link(
                &mut txn.open_table(EDGES_TABLE).unwrap(),
                &mut txn.open_table(EDGES_REVERSE_TABLE).unwrap(),
                NodeRef::Memory(src),
                EdgeKindRef::Builtin(EdgeKind::FollowedBy),
                NodeRef::Memory(dst),
                zero_disambiguator(),
                &EdgeData::new(1.0, origin::EXPLICIT, derived_by::CLIENT, 1),
            )
            .unwrap();
            {
                let mut table = txn.open_table(MEMORIES_TABLE).unwrap();
                for (id, outgoing, incoming) in [(src, 2, 1), (dst, 0, 1)] {
                    let mut row = table.get(id.to_be_bytes()).unwrap().unwrap().value();
                    row.edges_out_count = outgoing;
                    row.edges_in_count = incoming;
                    table.insert(id.to_be_bytes(), row).unwrap();
                }
            }
            txn.commit().unwrap();
            committed.send(()).unwrap();
        });
        wait_for_commit
            .recv_timeout(Duration::from_secs(5))
            .unwrap();
        let still_old = collect_mismatches(
            &read,
            None,
            config.batch_size,
            Instant::now() + config.max_runtime,
        )
        .unwrap();
        assert_eq!(still_old.mismatches.len(), 1);
        assert_eq!(still_old.mismatches[0].id, src);
        drop(read);
        writer.join().unwrap();

        let txn = fx.metadata.write_txn().unwrap();
        assert_eq!(apply_edge_repairs(&txn, &plan).unwrap(), 0);
        txn.commit().unwrap();
        let txn = fx.metadata.read_txn().unwrap();
        let table = txn.open_table(MEMORIES_TABLE).unwrap();
        let row = table.get(src.to_be_bytes()).unwrap().unwrap().value();
        assert_eq!((row.edges_out_count, row.edges_in_count), (2, 1));
    }

    #[test]
    fn registry_repairs_complete_across_multiple_chunks() {
        glommio_run(|| async {
            let fx = fixture();
            let namespace = NamespaceId::SYSTEM;
            let spaces = [SpaceId::default(), SpaceId::from([7; 16])];
            let mut session = SessionMetadata::new(42, None);
            session.memory_count = 99;
            for (slot, space) in spaces.into_iter().enumerate() {
                seed_space(&fx.metadata, namespace, space, 99, 99);
                seed_space_memory(
                    &fx.metadata,
                    slot as u64 + 100,
                    namespace,
                    space,
                    true,
                    SessionId(1),
                );
                write_session(
                    &fx.metadata,
                    session_key(namespace.raw(), space.into(), 1),
                    &session,
                );
            }
            let mut config = WorkerConfig::defaults_for(WorkerKind::CounterReconcile);
            config.max_runtime = Duration::ZERO;
            let worker = CounterReconcileWorker::new().with_config(config);

            for cycle in 0..4 {
                assert_eq!(do_reconcile_cycle(&worker, &fx.ctx).await.unwrap(), 1);
                let registry_pending = !worker.registry_cursors.lock().is_empty();
                assert_eq!(registry_pending, cycle < 3);
            }
            for space in spaces {
                let row = read_space(&fx.metadata, namespace, space);
                assert_eq!((row.memory_count, row.tombstone_count), (1, 0));
                let key = session_key(namespace.raw(), space.into(), 1);
                assert_eq!(read_session(&fx.metadata, key).memory_count, 1);
            }
        });
    }

    #[test]
    fn one_session_recount_plan_is_applied_across_multiple_transactions() {
        glommio_run(|| async {
            let fx = fixture();
            let namespace = NamespaceId::SYSTEM;
            let space = SpaceId::default();
            seed_space(&fx.metadata, namespace, space, 1, 0);
            seed_space_memory(&fx.metadata, 100, namespace, space, true, SessionId(300));
            let keys = (1..=300).map(|id| session_key(namespace.raw(), space.into(), id));
            let mut session = SessionMetadata::new(42, None);
            session.memory_count = 99;
            let txn = fx.metadata.write_txn().unwrap();
            {
                let mut table = txn.open_table(SESSIONS_TABLE).unwrap();
                for key in keys.clone() {
                    table.insert(key, session.clone()).unwrap();
                }
            }
            txn.commit().unwrap();

            let mut config = WorkerConfig::defaults_for(WorkerKind::CounterReconcile);
            config.max_runtime = Duration::from_secs(60);
            let plan = plan_registry_repairs(
                &fx.metadata,
                Some(RegistryCursor::StartSessions),
                Instant::now() + config.max_runtime,
            )
            .unwrap();
            assert_eq!(plan.sessions_checked, 300);
            assert_eq!(plan.session_mismatches.len(), 300);
            assert!(plan.next.is_none());

            let worker = CounterReconcileWorker::new().with_config(config);
            assert_eq!(do_reconcile_cycle(&worker, &fx.ctx).await.unwrap(), 300);
            assert!(worker.registry_cursors.lock().is_empty());
            let txn = fx.metadata.read_txn().unwrap();
            let table = txn.open_table(SESSIONS_TABLE).unwrap();
            for (index, key) in keys.enumerate() {
                let row = table.get(key).unwrap().unwrap().value();
                assert_eq!(row.memory_count, u32::from(index == 299));
            }
        });
    }

    #[test]
    fn shutdown_between_registry_transactions_keeps_registry_cursor() {
        glommio_run(|| async {
            let fx = fixture();
            let namespace = NamespaceId::SYSTEM;
            let space = SpaceId::default();
            seed_space(&fx.metadata, namespace, space, 1, 0);
            seed_space_memory(&fx.metadata, 100, namespace, space, true, SessionId(300));
            let keys = (1..=300).map(|id| session_key(namespace.raw(), space.into(), id));
            let mut session = SessionMetadata::new(42, None);
            session.memory_count = 99;
            let txn = fx.metadata.write_txn().unwrap();
            {
                let mut table = txn.open_table(SESSIONS_TABLE).unwrap();
                for key in keys.clone() {
                    table.insert(key, session.clone()).unwrap();
                }
            }
            txn.commit().unwrap();

            let mut config = WorkerConfig::defaults_for(WorkerKind::CounterReconcile);
            config.max_runtime = Duration::from_secs(60);
            let worker = CounterReconcileWorker::new().with_config(config);
            worker.set_registry_cursor(namespace, Some(RegistryCursor::StartSessions));
            let first = keys.clone().next().unwrap();
            let fixed = reconcile_until_shutdown(&worker, &fx.ctx, || {
                if read_session(&fx.metadata, first).memory_count == 0 {
                    fx.ctx
                        .shutdown
                        .store(true, std::sync::atomic::Ordering::Relaxed);
                }
                fx.ctx.is_shutdown()
            })
            .await
            .unwrap();

            assert_eq!(fixed, REPAIR_BATCH_LIMIT);
            assert!(matches!(
                worker.registry_cursors.lock().get(&namespace),
                Some(RegistryCursor::StartSessions)
            ));
            for (index, key) in keys.clone().enumerate() {
                let expected = if index < REPAIR_BATCH_LIMIT { 0 } else { 99 };
                assert_eq!(read_session(&fx.metadata, key).memory_count, expected);
            }

            fx.ctx
                .shutdown
                .store(false, std::sync::atomic::Ordering::Relaxed);
            assert_eq!(do_reconcile_cycle(&worker, &fx.ctx).await.unwrap(), 44);
            for (index, key) in keys.enumerate() {
                assert_eq!(
                    read_session(&fx.metadata, key).memory_count,
                    u32::from(index == 299)
                );
            }
        });
    }

    #[test]
    fn shutdown_at_edge_chunk_boundary_preserves_progress() {
        glommio_run(|| async {
            let fx = fixture();
            let namespace = NamespaceId::SYSTEM;
            let space = SpaceId::default();
            seed_space(&fx.metadata, namespace, space, 99, 0);
            let ids: Vec<_> = (1..=257)
                .map(|slot| seed_drifting_memory(&fx.metadata, slot, namespace))
                .collect();
            let mut config = WorkerConfig::defaults_for(WorkerKind::CounterReconcile);
            config.batch_size = ids.len();
            config.max_runtime = Duration::from_secs(60);
            let worker = CounterReconcileWorker::new().with_config(config);

            let checks = std::cell::Cell::new(0);
            let fixed = reconcile_until_shutdown(&worker, &fx.ctx, || {
                let check = checks.get();
                checks.set(check + 1);
                if check == 2 {
                    fx.ctx
                        .shutdown
                        .store(true, std::sync::atomic::Ordering::Relaxed);
                }
                fx.ctx.is_shutdown()
            })
            .await
            .unwrap();

            assert_eq!(fixed, REPAIR_BATCH_LIMIT);
            assert_eq!(read_space(&fx.metadata, namespace, space).memory_count, 99);
            let txn = fx.metadata.read_txn().unwrap();
            assert_eq!(
                counter_reconcile_cursor::read(&txn).unwrap(),
                Some(ids[REPAIR_BATCH_LIMIT - 1])
            );
            drop(txn);

            fx.ctx
                .shutdown
                .store(false, std::sync::atomic::Ordering::Relaxed);
            assert_eq!(do_reconcile_cycle(&worker, &fx.ctx).await.unwrap(), 2);
            let txn = fx.metadata.read_txn().unwrap();
            assert_eq!(counter_reconcile_cursor::read(&txn).unwrap(), None);
            drop(txn);
            assert_eq!(do_reconcile_cycle(&worker, &fx.ctx).await.unwrap(), 0);
        });
    }

    #[test]
    fn edge_repairs_multiple_chunks_in_one_cycle() {
        glommio_run(|| async {
            let fx = fixture();
            let ids: Vec<_> = (100..400)
                .map(|slot| seed_drifting_memory(&fx.metadata, slot, NamespaceId::SYSTEM))
                .collect();

            let worker = CounterReconcileWorker::new();
            assert_eq!(
                do_reconcile_cycle(&worker, &fx.ctx).await.unwrap(),
                ids.len()
            );
            assert!(worker.registry_cursors.lock().is_empty());
            let txn = fx.metadata.read_txn().unwrap();
            let table = txn.open_table(MEMORIES_TABLE).unwrap();
            for id in ids {
                let row = table.get(id.to_be_bytes()).unwrap().unwrap().value();
                assert_eq!((row.edges_out_count, row.edges_in_count), (0, 0));
            }
        });
    }
}
