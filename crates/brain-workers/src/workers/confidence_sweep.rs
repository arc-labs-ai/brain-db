//! ConfidenceSweepWorker — periodic Statement confidence refresh.
//!
//! ## What it guarantees
//!
//! A Statement's stored confidence is a snapshot, computed at write or
//! touch time (statement_create / statement_supersede / evidence
//! changes). It is *not* recomputed at read. This worker is the only
//! thing that ages it: without a sweep, a Statement whose evidence has
//! aged keeps reporting the confidence it was written with, forever.
//!
//! Confidence is a retrieval **floor**, not a ranking weight — the
//! filter chain drops a row whose confidence is below the query's
//! `confidence_min` and otherwise ignores it. So a stale-high
//! confidence does not inflate a row's rank; it lets a row through a
//! floor it should no longer clear.
//!
//! The worker walks active Statement rows on a slow cadence, recomputes
//! confidence via the noisy-OR aggregation in
//! `brain_core::aggregate_confidence`, and writes the new value back
//! when it moved beyond a small floor. Rows under a minimum age
//! (default 1 day) are left alone.
//!
//! A row is swept only when at least one of its evidence entries
//! carries per-entry confidence (`confidence_milli > 0`), the same
//! condition the write path aggregates under. A statement whose
//! evidence cites memory ids without per-entry confidence has no
//! aggregate to derive, so it keeps the confidence its writer set and
//! this worker never overwrites it with a zero.
//!
//! ## Idempotency
//!
//! Two ticks in a row over the same data converge: after the first
//! tick writes a row's recomputed confidence, the second tick
//! recomputes against the same evidence + `now` and observes
//! `|new - stored| < min_drift`, so no update happens. The property
//! holds even when `max_change_per_tick` clamps drift: subsequent
//! ticks chip away at the gap until convergence.
//!
//! ## Bounded drift
//!
//! `max_change_per_tick` caps how far a single tick can move stored
//! confidence per row. This smooths convergence and keeps a single
//! pathological row from yanking its bucket on `STATEMENTS_BY_PREDICATE`
//! mid-cycle. Set to `0.0` to disable clamping (each row jumps directly
//! to the target).
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use brain_core::{aggregate_confidence, ConfidenceConfig, EvidenceEntry, StatementKind};
use brain_core::{EvidenceOverflowId, StatementId};
use brain_metadata::statement::{evidence_overflow_load, rekey_predicate_index};
use brain_metadata::tables::statement::{EvidenceEntryRow, OpenStatementRows, StatementMetadata};
use brain_ops::ConfidenceSweepMetrics;
use brain_planner::executor::context::NamespaceStores;
use brain_planner::SharedMetadataDb;
use parking_lot::Mutex;
use redb::ReadableTable;
use tracing::{debug, trace, warn};

use crate::config::{WorkerConfig, WorkerKind};
use crate::context::WorkerContext;
use crate::error::WorkerError;
use crate::worker::Worker;

// ---------------------------------------------------------------------------
// Knobs.
// ---------------------------------------------------------------------------

/// Default cadence: 1 h.
pub const DEFAULT_INTERVAL_SECS: u64 = 3600;
pub const DEFAULT_BATCH_SIZE: usize = 256;
pub const DEFAULT_MAX_PER_TICK: usize = 4_096;
pub const DEFAULT_MIN_AGE_SECONDS: u64 = 86_400;
pub const DEFAULT_MIN_DRIFT_FOR_WRITE: f32 = 0.001;
pub const DEFAULT_MAX_CHANGE_PER_TICK: f32 = 0.02;

/// Per-cycle knobs. `WorkerConfig` covers `interval / batch_size /
/// max_runtime`; this struct holds the sweep-specific tuning.
#[derive(Clone, Copy, Debug)]
pub struct ConfidenceSweepKnobs {
    /// Size of the scan window per tick, in rows *scanned* (not rows
    /// collected). The scan resumes from a persisted cursor, advances by
    /// up to this many rows, then stops; the next tick continues after
    /// the last-visited row and wraps to the start on a full pass. Larger
    /// windows move the system to steady state faster on a fresh
    /// deployment; smaller windows keep each read txn short.
    pub max_per_tick: usize,
    /// Skip rows whose `extracted_at_unix_nanos > now - this`. Defaults
    /// to 1 day so freshly written rows don't get touched by the next
    /// sweep tick — they already carry their write-time confidence.
    pub min_age_seconds: u64,
    /// Don't write when `|new - stored| < min_drift_for_write`. Avoids
    /// flooding redb with no-op page updates when the aggregate barely
    /// moved.
    pub min_drift_for_write: f32,
    /// Cap on how much one tick can move a single row's stored
    /// confidence. `0.0` disables the cap (each row jumps to its
    /// target).
    pub max_change_per_tick: f32,
}

impl Default for ConfidenceSweepKnobs {
    fn default() -> Self {
        Self {
            max_per_tick: DEFAULT_MAX_PER_TICK,
            min_age_seconds: DEFAULT_MIN_AGE_SECONDS,
            min_drift_for_write: DEFAULT_MIN_DRIFT_FOR_WRITE,
            max_change_per_tick: DEFAULT_MAX_CHANGE_PER_TICK,
        }
    }
}

// ---------------------------------------------------------------------------
// Worker.
// ---------------------------------------------------------------------------

pub struct ConfidenceSweepWorker {
    config: WorkerConfig,
    knobs: ConfidenceSweepKnobs,
    confidence_config: ConfidenceConfig,
    /// The namespace-store resolver. A statement row lives in its own
    /// namespace's database under `ns/<id>/`, never in the shard-level
    /// store, so the sweep resolves one store per namespace directory
    /// through [`NamespaceStores::sweep_targets`] and the shared store is
    /// not among them. A worker handed a single `Arc<MetadataDb>` was
    /// handed the shard store by its wiring and swept a table no tenant
    /// row is ever written to.
    stores: NamespaceStores,
    metrics: Option<Arc<ConfidenceSweepMetrics>>,
    /// Wrapping scan cursor across ticks. `None` means "start from the
    /// beginning of `STATEMENTS_TABLE`". Each tick resumes strictly
    /// after this key and advances it to the last row it visited; a tick
    /// that reaches the end of the table wraps back to `None`. Without
    /// this, every tick re-scanned the same first `max_per_tick` rows in
    /// key order and statements past that window were never refreshed.
    /// In-process only (lost on restart) — that is safe because the
    /// confidence recompute is idempotent, so a restart merely re-scans
    /// from the top.
    ///
    /// One cursor for every store the tick visits, as the other sweeps in
    /// this crate keep one: the window each store scans starts where the
    /// previous store's left off, so a tick covers the same total number of
    /// rows and a given store is revisited every few ticks rather than every
    /// one. Coverage still wraps, which is all an idempotent recompute needs.
    /// A per-store cursor needs the namespace id beside each store, and
    /// `sweep_targets()` returns handles without ids.
    cursor: Mutex<Option<StatementId>>,
}

impl ConfidenceSweepWorker {
    /// Construct with the default cadence + knobs. Override the cadence
    /// with [`Self::with_interval_secs`], which the shard wires from
    /// `[workers.confidence_sweep] interval_secs`.
    #[must_use]
    pub fn new(stores: NamespaceStores) -> Self {
        let mut config = WorkerConfig::defaults_for(WorkerKind::ConfidenceSweep);
        config.interval = Duration::from_secs(DEFAULT_INTERVAL_SECS);
        // NOTE: the per-tick scan window is bounded by `knobs.max_per_tick`,
        // not `WorkerConfig::batch_size`. `batch_size` is retained here for
        // scheduler/telemetry uniformity with the other workers but does
        // not pace this scan; tune the window via `max_per_tick`.
        config.batch_size = DEFAULT_BATCH_SIZE;
        Self {
            config,
            knobs: ConfidenceSweepKnobs::default(),
            confidence_config: ConfidenceConfig::default_v1(),
            stores,
            metrics: None,
            cursor: Mutex::new(None),
        }
    }

    /// Override the sweep cadence. The shard supplies
    /// `[workers.confidence_sweep] interval_secs`; a zero value is
    /// clamped to 1 second so the scheduler never busy-loops.
    #[must_use]
    pub fn with_interval_secs(mut self, interval_secs: u64) -> Self {
        self.config.interval = Duration::from_secs(interval_secs.max(1));
        self
    }

    #[must_use]
    pub fn with_config(mut self, cfg: WorkerConfig) -> Self {
        self.config = cfg;
        self
    }

    #[must_use]
    pub fn with_knobs(mut self, knobs: ConfidenceSweepKnobs) -> Self {
        self.knobs = knobs;
        self
    }

    #[must_use]
    pub fn with_confidence_config(mut self, cfg: ConfidenceConfig) -> Self {
        self.confidence_config = cfg;
        self
    }

    #[must_use]
    pub fn with_metrics(mut self, metrics: Arc<ConfidenceSweepMetrics>) -> Self {
        self.metrics = Some(metrics);
        self
    }

    /// One sweep tick. Public so integration tests can drive the
    /// worker without spinning up the scheduler.
    pub async fn tick(&self, ctx: &WorkerContext) -> Result<usize, WorkerError> {
        let started = Instant::now();
        let now_ns = now_unix_nanos();
        if let Some(m) = &self.metrics {
            m.inc_cycles();
        }
        let mut total = 0usize;
        for metadata in self.stores.sweep_targets() {
            if ctx.is_shutdown() {
                break;
            }
            total = total.saturating_add(self.sweep_store(&metadata, ctx, now_ns, started).await?);
        }
        Ok(total)
    }

    /// One tick's work against one namespace's store.
    async fn sweep_store(
        &self,
        metadata: &SharedMetadataDb,
        ctx: &WorkerContext,
        now_ns: u64,
        started: Instant,
    ) -> Result<usize, WorkerError> {
        // ── Read phase: scan a moving window of up to `max_per_tick`
        // rows, resuming from the persisted cursor. ─────────────────
        let scan =
            match self.collect_candidates(metadata, ctx, now_ns, self.knobs.max_per_tick.max(1)) {
                Ok(c) => c,
                Err(e) => {
                    if let Some(m) = &self.metrics {
                        m.observe_duration(started.elapsed().as_secs_f64());
                    }
                    return Err(e);
                }
            };
        // Advance the cursor before any early return so a window of only
        // ineligible rows still makes forward progress instead of pinning
        // the scan at the head of the table forever.
        {
            let mut cursor = self.cursor.lock();
            *cursor = if scan.reached_end {
                None // wrap: next tick starts a fresh pass
            } else {
                scan.last_scanned
            };
        }
        let candidates = scan.candidates;
        let scanned = candidates.len();
        if let Some(m) = &self.metrics {
            m.add_rows_swept(scanned as u64);
        }
        if candidates.is_empty() {
            if let Some(m) = &self.metrics {
                m.set_last_avg_drift(0.0);
                m.observe_duration(started.elapsed().as_secs_f64());
            }
            return Ok(0);
        }

        glommio::executor().yield_if_needed().await;

        // ── Compute targets (no lock held). ─────────────────────────
        let mut updates: Vec<PendingUpdate> = Vec::new();
        let mut drift_sum: f64 = 0.0;
        for cand in &candidates {
            if ctx.is_shutdown() {
                break;
            }
            let target =
                aggregate_confidence(&cand.evidence, now_ns, cand.kind, &self.confidence_config);
            let delta = target - cand.stored_confidence;
            if delta.abs() < self.knobs.min_drift_for_write {
                continue;
            }
            let bounded = if self.knobs.max_change_per_tick > 0.0 {
                let cap = self.knobs.max_change_per_tick;
                cand.stored_confidence + delta.clamp(-cap, cap)
            } else {
                target
            };
            let new_confidence = bounded.clamp(0.0, 1.0);
            // Re-check the floor against the *clamped* value — when the
            // cap is so tight the post-clamp drift is below the floor,
            // we leave the row for the next tick (convergence still
            // happens, just over more cycles).
            if (new_confidence - cand.stored_confidence).abs() < self.knobs.min_drift_for_write {
                continue;
            }
            drift_sum += f64::from((new_confidence - cand.stored_confidence).abs());
            updates.push(PendingUpdate {
                id: cand.id,
                old_confidence: cand.stored_confidence,
                new_confidence,
                predicate_id: cand.predicate_id,
                kind_byte: cand.kind_byte,
            });
        }

        glommio::executor().yield_if_needed().await;

        // ── Write phase: apply in a single wtxn. ───────────────────
        let n_updates = updates.len();
        if !updates.is_empty() {
            if let Err(e) = self.apply_updates(metadata, &updates) {
                if let Some(m) = &self.metrics {
                    m.observe_duration(started.elapsed().as_secs_f64());
                }
                return Err(e);
            }
        }

        let avg_drift = if n_updates == 0 {
            0.0
        } else {
            (drift_sum / n_updates as f64) as f32
        };
        if let Some(m) = &self.metrics {
            m.add_rows_updated(n_updates as u64);
            m.set_last_avg_drift(avg_drift);
            m.observe_duration(started.elapsed().as_secs_f64());
        }

        if n_updates > 0 {
            debug!(
                target: "brain_workers::confidence_sweep",
                scanned,
                updated = n_updates,
                avg_drift,
                duration_ms = started.elapsed().as_millis() as u64,
                "confidence sweep applied",
            );
        } else {
            trace!(
                target: "brain_workers::confidence_sweep",
                scanned,
                duration_ms = started.elapsed().as_millis() as u64,
                "confidence sweep tick (no updates)",
            );
        }

        Ok(n_updates)
    }

    /// Read-phase: scan a window of up to `cap` rows of `STATEMENTS_TABLE`,
    /// resuming strictly after the persisted cursor, pick rows that pass
    /// the eligibility checks, materialise their evidence. The window is
    /// bounded by rows *scanned* (not rows collected) so per-tick work is
    /// bounded and the window advances predictably even when eligible
    /// rows are sparse — over successive ticks every active statement is
    /// eventually visited, then the cursor wraps.
    fn collect_candidates(
        &self,
        metadata: &SharedMetadataDb,
        ctx: &WorkerContext,
        now_ns: u64,
        cap: usize,
    ) -> Result<ScanResult, WorkerError> {
        let min_age_ns = self.knobs.min_age_seconds.saturating_mul(1_000_000_000);
        let cutoff_ns = now_ns.saturating_sub(min_age_ns);

        let start_cursor: Option<StatementId> = *self.cursor.lock();
        // redb ranges are half-open (`>= from`); bump the cursor's last
        // byte so we resume strictly *after* the row we last visited.
        let from_key: [u8; 16] = match start_cursor {
            Some(id) => bump_be_u128(id.to_bytes()),
            None => [0u8; 16],
        };

        let rtxn = metadata
            .read_txn()
            .map_err(|e| WorkerError::Internal(format!("confidence sweep rtxn: {e}")))?;
        let table = rtxn
            .open_statement_rows()
            .map_err(|e| WorkerError::Internal(format!("open STATEMENTS: {e}")))?;

        let mut out: Vec<Candidate> = Vec::new();
        let mut last_scanned: Option<StatementId> = None;
        let mut scanned = 0usize;
        let mut reached_end = true;
        let iter = table
            .range(from_key..)
            .map_err(|e| WorkerError::Internal(format!("range STATEMENTS: {e}")))?;
        for entry in iter {
            if ctx.is_shutdown() {
                reached_end = false;
                break;
            }
            let (key, value) =
                entry.map_err(|e| WorkerError::Internal(format!("decode STATEMENTS row: {e}")))?;
            let id_bytes = key.value();
            let meta = value.value();
            last_scanned = Some(StatementId::from(id_bytes));
            scanned += 1;

            if is_eligible(&meta, cutoff_ns) {
                if let Some(kind) = meta.kind() {
                    // Event rows can't decay — only skip them when decay
                    // is disabled, which is the default. Saves the
                    // evidence materialisation cost.
                    let skip_event = matches!(kind, StatementKind::Event)
                        && self.confidence_config.event_decay_disabled;
                    if !skip_event {
                        match materialise_evidence(&rtxn, &meta) {
                            Ok(evidence) if evidence.iter().any(|e| e.confidence_milli > 0) => out
                                .push(Candidate {
                                    id: StatementId::from(id_bytes),
                                    kind,
                                    kind_byte: meta.kind,
                                    stored_confidence: meta.confidence,
                                    predicate_id: meta.predicate_id,
                                    evidence,
                                }),
                            // No evidence, or evidence that cites memory
                            // ids without per-entry confidence: there is
                            // no aggregate to derive, so the statement
                            // keeps the confidence its writer set.
                            Ok(_) => {}
                            Err(e) => {
                                warn!(
                                    target: "brain_workers::confidence_sweep",
                                    statement_id = ?StatementId::from(id_bytes),
                                    error = %e,
                                    "could not materialise evidence; skipping row",
                                );
                            }
                        }
                    }
                }
            }

            // Window is bounded by rows scanned, so the cursor advances a
            // fixed step each tick regardless of how many rows qualified.
            if scanned >= cap {
                reached_end = false;
                break;
            }
        }
        Ok(ScanResult {
            candidates: out,
            last_scanned,
            reached_end,
        })
    }

    /// Write-phase: open one wtxn, write each row, fix up the
    /// `STATEMENTS_BY_PREDICATE` bucket when it moved.
    fn apply_updates(
        &self,
        metadata: &SharedMetadataDb,
        updates: &[PendingUpdate],
    ) -> Result<(), WorkerError> {
        let wtxn = metadata
            .statement_write_txn()
            .map_err(|e| WorkerError::Internal(format!("confidence sweep wtxn: {e}")))?;
        // Bucket re-keys deferred until the STATEMENTS handle drops — the
        // shared `rekey_predicate_index` opens STATEMENTS_BY_PREDICATE
        // itself, and redb forbids holding two handles to one table.
        // Tuple: (scope, predicate_id, kind, old_confidence, new_confidence, id).
        // The scope is captured from each row so the predicate-index
        // re-key targets the same `(namespace, space)` keyspace the row
        // lives in — the index is scope-prefixed.
        let mut rekey_moves: Vec<(brain_metadata::RowScope, u32, u8, f32, f32, [u8; 16])> =
            Vec::new();
        {
            let mut s_table = wtxn
                .open_statement_rows_mut()
                .map_err(|e| WorkerError::Internal(format!("open STATEMENTS (w): {e}")))?;
            for u in updates {
                let key = u.id.to_bytes();
                let prior = s_table
                    .get(key)
                    .map_err(|e| WorkerError::Internal(format!("get STATEMENTS row: {e}")))?
                    .map(|g| g.value());
                let Some(mut meta) = prior else { continue };
                // Defensive: if the row changed under us (concurrent
                // supersede / tombstone) skip it — let the next tick
                // pick it up.
                if (meta.confidence - u.old_confidence).abs() > self.knobs.min_drift_for_write {
                    continue;
                }
                if meta.is_tombstoned() || meta.is_current == 0 {
                    continue;
                }
                let old_conf = meta.confidence;
                let row_scope =
                    brain_metadata::RowScope::from_bytes(meta.namespace_id, meta.space_id_bytes);
                meta.confidence = u.new_confidence;
                s_table
                    .put_graph_row(&key, &meta)
                    .map_err(|e| WorkerError::Internal(format!("insert STATEMENTS: {e}")))?;
                rekey_moves.push((
                    row_scope,
                    u.predicate_id,
                    u.kind_byte,
                    old_conf,
                    u.new_confidence,
                    key,
                ));
            }
        }
        // Re-key the predicate-bucket index for every row whose confidence
        // moved. The helper is a no-op when the coarse bucket is
        // unchanged and is ownership-guarded against evicting a
        // bucket-sharing sibling.
        for (scope, pred, kind, old_conf, new_conf, id) in rekey_moves {
            rekey_predicate_index(&wtxn, scope, pred, kind, old_conf, new_conf, &id)
                .map_err(|e| WorkerError::Internal(format!("rekey by_predicate: {e}")))?;
        }
        wtxn.commit()
            .map_err(|e| WorkerError::Internal(format!("confidence sweep commit: {e}")))?;
        Ok(())
    }
}

impl Worker for ConfidenceSweepWorker {
    fn name(&self) -> &'static str {
        WorkerKind::ConfidenceSweep.name()
    }

    fn kind(&self) -> WorkerKind {
        WorkerKind::ConfidenceSweep
    }

    fn config(&self) -> WorkerConfig {
        self.config.clone()
    }

    fn run_cycle<'a>(
        &'a self,
        ctx: &'a WorkerContext,
    ) -> Pin<Box<dyn Future<Output = Result<usize, WorkerError>> + 'a>> {
        Box::pin(self.tick(ctx))
    }
}

// ---------------------------------------------------------------------------
// Helpers — pulled out so unit tests can target them directly.
// ---------------------------------------------------------------------------

/// `decay(age_seconds, kind)` — the per-kind decay function
/// used inside `aggregate_confidence`. Exposed here so the worker's
/// tests can sanity-check the numbers without going through the full
/// noisy-OR path.
///
/// - Fact: 365-day half-life characteristic time (`exp(-age / half_life)`).
/// - Preference: 60-day half-life characteristic time.
/// - Event: no decay (returns 1.0).
#[must_use]
pub fn decay(age_seconds: u64, kind: StatementKind, config: &ConfidenceConfig) -> f32 {
    brain_core::resolution::confidence::decay_for(kind, age_seconds as f32, config)
}

/// A Statement row qualifies for the sweep iff it is current
/// (not tombstoned, not superseded) and was extracted at least
/// `cutoff_ns` ago.
fn is_eligible(meta: &StatementMetadata, cutoff_ns: u64) -> bool {
    if meta.is_tombstoned() || meta.is_current == 0 {
        return false;
    }
    if meta.extracted_at_unix_nanos > cutoff_ns {
        return false;
    }
    true
}

fn now_unix_nanos() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| u64::try_from(d.as_nanos()).unwrap_or(u64::MAX))
        .unwrap_or(0)
}

/// Materialise a `StatementMetadata` row's evidence into `EvidenceEntry`
/// values. Inline rows decode directly; overflow rows load via
/// `evidence_overflow_load`.
fn materialise_evidence(
    rtxn: &redb::ReadTransaction,
    meta: &StatementMetadata,
) -> Result<Vec<EvidenceEntry>, WorkerError> {
    if let Some(overflow_bytes) = meta.evidence_overflow_id_bytes {
        let overflow_id = EvidenceOverflowId::from(overflow_bytes);
        let resolved = evidence_overflow_load(rtxn, meta.scope(), overflow_id)
            .map_err(|e| WorkerError::Internal(format!("overflow load: {e}")))?
            .unwrap_or_default();
        return Ok(resolved);
    }
    Ok(meta
        .evidence_inline
        .iter()
        .map(EvidenceEntryRow::to_entry)
        .collect())
}

// Only the sweep's own tests build evidence entries by hand; the production
// path reads them from the store. Gated rather than suppressed, so the lib
// build does not carry a constructor nothing calls — nor the two ids that
// only this helper names.
#[cfg(test)]
use brain_core::{ExtractorId, MemoryId};

#[cfg(test)]
fn evidence_entry(memory_byte: u8, confidence: f32, timestamp_unix_nanos: u64) -> EvidenceEntry {
    evidence_entry_by(1, memory_byte, confidence, timestamp_unix_nanos)
}

#[cfg(test)]
fn evidence_entry_by(
    source_group_id: u64,
    memory_byte: u8,
    confidence: f32,
    timestamp_unix_nanos: u64,
) -> EvidenceEntry {
    EvidenceEntry::from_parts(
        MemoryId::pack(
            (memory_byte as u16).into(),
            brain_core::SessionId::DEFAULT.into(),
            0,
        ),
        brain_core::SourceGroup::from_group_id(source_group_id),
        confidence,
        timestamp_unix_nanos,
        ExtractorId::from(0),
    )
}

/// Big-endian increment by one, saturating at all-ones (no wraparound).
/// Used to turn redb's half-open `>= from` range into a strict `> cursor`
/// resume. Saturation is harmless: an all-ones `from` key yields an empty
/// range, which the caller treats as "reached the end, wrap".
fn bump_be_u128(mut bytes: [u8; 16]) -> [u8; 16] {
    for i in (0..16).rev() {
        let (v, overflow) = bytes[i].overflowing_add(1);
        bytes[i] = v;
        if !overflow {
            return bytes;
        }
    }
    [0xFF; 16]
}

/// Result of one read-phase window scan.
#[derive(Debug)]
struct ScanResult {
    /// Eligible rows with materialised evidence, ready for recompute.
    candidates: Vec<Candidate>,
    /// Key of the last row the scan visited this window, or `None` if the
    /// window was empty. Drives the cursor forward.
    last_scanned: Option<StatementId>,
    /// True iff the scan exhausted the range (a full pass) rather than
    /// stopping at the per-tick window cap or on shutdown.
    reached_end: bool,
}

#[derive(Debug)]
struct Candidate {
    id: StatementId,
    kind: StatementKind,
    kind_byte: u8,
    stored_confidence: f32,
    predicate_id: u32,
    evidence: Vec<EvidenceEntry>,
}

#[derive(Debug)]
struct PendingUpdate {
    id: StatementId,
    old_confidence: f32,
    new_confidence: f32,
    predicate_id: u32,
    kind_byte: u8,
}

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

#[cfg(all(test, not(miri)))]
mod tests {
    use std::rc::Rc;
    fn __ts() -> brain_metadata::RowScope {
        brain_metadata::RowScope::from_bytes(brain_core::NamespaceId::SYSTEM.raw(), [0xA1; 16])
    }

    use super::*;
    use brain_core::{Entity, EntityType, EvidenceRef, Statement, StatementObject, SubjectRef};
    use brain_core::{
        EntityId, EvidenceOverflowId, ExtractorId, MemoryId, PredicateId, SessionId, StatementId,
    };
    use brain_core::{Polarity, TrustTier, WriterChannel};
    use brain_embed::{Dispatcher, VECTOR_DIM};
    use brain_index::statement_hnsw::{StatementHnswIndex, StatementHnswParams};

    use brain_metadata::entity::ops::entity_put_named;
    use brain_metadata::schema::predicate::predicate_intern_or_get;
    use brain_metadata::statement::{allocate_evidence_overflow, statement_create, statement_get};
    use brain_metadata::tables::entity_mention::{fixture_entity_keys, FIXTURE_SUBJECT};
    use brain_metadata::tables::memory::{memory_scope_index_put, MemoryMetadata, MEMORIES_TABLE};
    use brain_metadata::MetadataDb;

    use parking_lot::RwLock;
    use std::sync::atomic::AtomicBool;
    use std::sync::Arc;

    const NS_PER_DAY: u64 = 86_400 * 1_000_000_000;

    fn ctx_now() -> u64 {
        // Frozen "now". Tests reference offsets relative to this.
        1_800_000_000_000_000_000
    }

    // ---------- Pure-function tests ----------

    #[test]
    fn decay_function_fact_half_life_at_365_days() {
        // uses `exp(-age / half_life)` — at age =
        // one half-life the decay factor is `1/e ≈ 0.3679`, not 0.5.
        // Confirm both the published number and the formula shape.
        let cfg = ConfidenceConfig::default_v1();
        let one_year_secs: u64 = 365 * 86_400;
        let d = decay(one_year_secs, StatementKind::Fact, &cfg);
        let expected = (-1.0_f32).exp();
        assert!(
            (d - expected).abs() < 1e-4,
            "decay(365d, Fact) = {d}, expected ~{expected}",
        );
        // At age 0 the factor is 1.0.
        assert!((decay(0, StatementKind::Fact, &cfg) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn decay_function_preference_half_life_at_60_days() {
        let cfg = ConfidenceConfig::default_v1();
        let sixty_days_secs: u64 = 60 * 86_400;
        let d = decay(sixty_days_secs, StatementKind::Preference, &cfg);
        let expected = (-1.0_f32).exp();
        assert!(
            (d - expected).abs() < 1e-4,
            "decay(60d, Preference) = {d}, expected ~{expected}",
        );
    }

    #[test]
    fn decay_function_event_no_decay() {
        let cfg = ConfidenceConfig::default_v1();
        assert_eq!(decay(1_000_000, StatementKind::Event, &cfg), 1.0);
        assert_eq!(decay(5 * 365 * 86_400, StatementKind::Event, &cfg), 1.0,);
    }

    #[test]
    fn noisy_or_aggregation_two_evidence_combines() {
        // Two Event-kind evidence rows at c=0.7 and c=0.8, no decay →
        // 1 - (1-0.7)*(1-0.8) = 1 - 0.3 * 0.2 = 0.94.
        let cfg = ConfidenceConfig::default_v1();
        let now = ctx_now();
        let e = [evidence_entry(1, 0.7, now), evidence_entry(2, 0.8, now)];
        let r = aggregate_confidence(&e, now, StatementKind::Event, &cfg);
        assert!((r - 0.94).abs() < 1e-4, "got {r}");
    }

    #[test]
    fn is_eligible_filters_match_post_filter_chain() {
        let now = ctx_now();
        let cutoff = now - NS_PER_DAY;
        let mut meta = StatementMetadata {
            statement_id_bytes: [0u8; 16],
            namespace_id: brain_core::NamespaceId::SYSTEM.raw(),
            space_id_bytes: [0xA1; 16],
            session_id: 0,
            chain_root_bytes: [0u8; 16],
            version: 1,
            kind: StatementKind::Fact.as_u8(),
            subject_entity_bytes: [0u8; 16],
            subject_kind: 0,
            predicate_id: 1,
            object_blob: Vec::new(),
            object_discriminant: 1,
            confidence: 0.9,
            extractor_id: 0,
            schema_version: 0,
            extracted_at_unix_nanos: cutoff - 1,
            valid_from_unix_nanos: None,
            valid_to_unix_nanos: None,
            event_at_unix_nanos: None,
            superseded_by_bytes: None,
            supersedes_bytes: None,
            evidence_inline: Vec::new(),
            evidence_overflow_id_bytes: None,
            tombstoned: 0,
            tombstoned_at_unix_nanos: None,
            tombstone_reason: 0,
            record_invalidated_at_unix_nanos: None,
            is_current: 1,
            // A claim this fixture writes is believed, affirmed, and recorded
            // by a first-party channel at the instant it was extracted.
            currency: brain_metadata::statement::resolve::currency_to_byte(
                brain_core::Currency::Current,
            ),
            state_since_unix_nanos: cutoff - 1,
            polarity: brain_metadata::statement::resolve::polarity_to_byte(
                brain_core::Polarity::Affirmed,
            ),
            tier: brain_metadata::statement::resolve::tier_to_byte(brain_core::TrustTier::Observed),
            writer_key_id: 0,
            writer_acts_as: None,
            writer_acts_as_kind: 0,
            asserted_by_bytes: None,
            flags: 0,
            is_stateful: 0,
        };
        assert!(is_eligible(&meta, cutoff));
        meta.tombstoned = 1;
        assert!(!is_eligible(&meta, cutoff));
        meta.tombstoned = 0;
        meta.is_current = 0;
        assert!(!is_eligible(&meta, cutoff));
        meta.is_current = 1;
        meta.extracted_at_unix_nanos = cutoff + 1;
        assert!(!is_eligible(&meta, cutoff));
    }

    // ---------- Integration tests over MetadataDb ----------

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
            [0u8; 16]
        }
    }

    struct Fixture {
        _dir: tempfile::TempDir,
        metadata: Arc<MetadataDb>,
        /// The resolver the worker is constructed over — the same one the
        /// context carries, so the sweep reaches `metadata`.
        stores: NamespaceStores,
        ctx: WorkerContext,
    }

    fn fixture() -> Fixture {
        let dir = tempfile::tempdir().unwrap();
        let dispatcher: Arc<dyn Dispatcher> = Arc::new(NoopDispatcher);
        let _statement_hnsw = Arc::new(RwLock::new(
            StatementHnswIndex::new(StatementHnswParams::default_v1()).unwrap(),
        ));
        let fx = crate::test_support::shard_fixture(dir.path(), dispatcher);
        // The store the sweep reaches, not the shard store.
        let metadata = fx.tenant.clone();
        let executor = fx.executor;
        let ops = Rc::new(brain_ops::test_support::ops_context_for_tests_owning_tempdir(executor));
        let ctx = WorkerContext {
            ops,
            shutdown: Arc::new(AtomicBool::new(false)),
        };
        let stores = ctx.ops.executor.stores.clone();
        Fixture {
            _dir: dir,
            metadata,
            stores,
            ctx,
        }
    }

    /// Evidence memories are resident in the statement's namespace and space.
    fn seed_evidence_memory(wtxn: &redb::WriteTransaction, slot: u32, created_at: u64) -> MemoryId {
        let id = MemoryId::pack(slot, SessionId::DEFAULT.into(), 0);
        let scope = __ts();
        let row = MemoryMetadata::new_active(
            id,
            scope.namespace(),
            scope.space(),
            SessionId::DEFAULT,
            id.slot(),
            id.version(),
            None,
            TrustTier::Observed,
            brain_core::MemoryKind::Episodic,
            [0; 16],
            0.5,
            16,
            created_at,
        );
        {
            let mut memories = wtxn.open_table(MEMORIES_TABLE).unwrap();
            memories.insert(&id.to_be_bytes(), row).unwrap();
        }
        memory_scope_index_put(
            wtxn,
            scope.namespace_id,
            scope.space_id_bytes,
            id.to_be_bytes(),
        )
        .unwrap();
        id
    }

    /// Seed one Fact statement with the given extraction time and a
    /// single evidence row at the same timestamp + confidence. Returns
    /// the StatementId.
    fn seed_statement_with_age(
        metadata: &Arc<MetadataDb>,
        n: u8,
        extracted_at: u64,
        evidence_confidence: f32,
        evidence_age_offset_ns: u64,
        kind: StatementKind,
    ) -> StatementId {
        let wtxn = metadata.statement_write_txn().unwrap();

        let subj = EntityId::new();
        let obj = EntityId::new();
        entity_put_named(
            &wtxn,
            &fixture_entity_keys(),
            __ts(),
            &Entity::new_active(
                subj,
                EntityType::PERSON_ID,
                format!("Subject{n}"),
                format!("subject{n}"),
                extracted_at,
            ),
            Some(FIXTURE_SUBJECT),
            SessionId::DEFAULT,
            MemoryId::pack(u32::from(n) + 1, SessionId::DEFAULT.into(), 0),
            extracted_at,
        )
        .unwrap();
        entity_put_named(
            &wtxn,
            &fixture_entity_keys(),
            __ts(),
            &Entity::new_active(
                obj,
                EntityType::PERSON_ID,
                format!("Object{n}"),
                format!("object{n}"),
                extracted_at,
            ),
            Some(FIXTURE_SUBJECT),
            SessionId::DEFAULT,
            MemoryId::pack(u32::from(n) + 1, SessionId::DEFAULT.into(), 0),
            extracted_at,
        )
        .unwrap();
        let pred = predicate_intern_or_get(
            &wtxn,
            brain_metadata::DeclScope::base("test"),
            &format!("p_{n}"),
            0,
            extracted_at,
        )
        .unwrap();

        let stmt_id = StatementId::new();
        // Evidence timestamp = extracted_at - offset (so the evidence
        // is older than the row by `offset` nanos).
        let evidence_ts = extracted_at.saturating_sub(evidence_age_offset_ns);
        let evidence = EvidenceRef::inline_from_slice(&[EvidenceEntry::from_parts(
            seed_evidence_memory(&wtxn, u32::from(n), evidence_ts),
            brain_core::SourceGroup::from_group_id(1),
            evidence_confidence,
            evidence_ts,
            ExtractorId::from(0),
        )]);
        let mut s = Statement::new_root(
            stmt_id,
            kind,
            SubjectRef::Entity(subj),
            pred,
            StatementObject::Entity(obj),
            Polarity::Affirmed,
            // Extraction observes; it does not vouch. §12a's ENCODE row.
            TrustTier::Observed,
            WriterChannel::first_party(1),
            // Stored confidence equals the per-evidence c — what the
            // wire write path would have computed at age 0.
            evidence_confidence,
            evidence,
            ExtractorId::from(0),
            extracted_at,
            1,
        );
        if matches!(kind, StatementKind::Event) {
            s.event_at_unix_nanos = Some(extracted_at);
        }
        let id = statement_create(
            &wtxn,
            __ts(),
            brain_core::SessionId::DEFAULT,
            &s,
            extracted_at,
        )
        .unwrap();
        wtxn.commit().unwrap();
        id
    }

    fn read_confidence(metadata: &Arc<MetadataDb>, id: StatementId) -> f32 {
        let rtxn = metadata.read_txn().unwrap();
        let s = statement_get(&rtxn, id).unwrap().unwrap();
        s.confidence
    }

    #[test]
    fn tick_decays_aged_facts() {
        // Seed a Fact whose evidence is one Fact-half-life old.
        // Expected target via noisy-OR: 1 - (1 - 0.9 / e).
        // = 1 - (1 - 0.331) = 0.331.
        // The default max_change_per_tick (0.02) clamps the drop, so a
        // single tick moves from 0.9 → 0.88. Disable the cap and assert
        // we converge to the target.
        let fx = fixture();
        let now = now_unix_nanos();
        let age_secs: u64 = 365 * 86_400;
        let age_ns = age_secs * 1_000_000_000;
        let extracted_at = now.saturating_sub(age_ns);
        let id =
            seed_statement_with_age(&fx.metadata, 0, extracted_at, 0.9, 0, StatementKind::Fact);

        let worker =
            ConfidenceSweepWorker::new(fx.stores.clone()).with_knobs(ConfidenceSweepKnobs {
                max_per_tick: 64,
                min_age_seconds: 0, // we want this row eligible
                min_drift_for_write: 0.001,
                max_change_per_tick: 0.0, // no clamping — jump to target
            });
        let updated = futures_lite::future::block_on(worker.tick(&fx.ctx)).unwrap();
        assert_eq!(updated, 1, "Fact row should have been updated");
        let new = read_confidence(&fx.metadata, id);
        let expected = 1.0 - (1.0 - 0.9 * (-1.0_f32).exp());
        assert!(
            (new - expected).abs() < 5e-3,
            "Fact decayed to {new}, expected ~{expected}",
        );
    }

    #[test]
    fn tick_idempotent_on_converged_set() {
        let fx = fixture();
        let now = now_unix_nanos();
        let age_ns: u64 = 365 * 86_400 * 1_000_000_000;
        let extracted_at = now.saturating_sub(age_ns);
        let id =
            seed_statement_with_age(&fx.metadata, 0, extracted_at, 0.9, 0, StatementKind::Fact);

        let knobs = ConfidenceSweepKnobs {
            max_per_tick: 64,
            min_age_seconds: 0,
            min_drift_for_write: 0.001,
            max_change_per_tick: 0.0,
        };
        let worker = ConfidenceSweepWorker::new(fx.stores.clone()).with_knobs(knobs);

        let first = futures_lite::future::block_on(worker.tick(&fx.ctx)).unwrap();
        assert_eq!(first, 1);
        let after_first = read_confidence(&fx.metadata, id);

        // Re-run: target hasn't moved (same `now_unix_nanos` to within
        // microseconds — drift < min_drift_for_write).
        let second = futures_lite::future::block_on(worker.tick(&fx.ctx)).unwrap();
        assert_eq!(second, 0, "converged set produces no updates");
        let after_second = read_confidence(&fx.metadata, id);
        assert!(
            (after_first - after_second).abs() < 1e-4,
            "stored confidence drifted between two converged ticks",
        );
    }

    #[test]
    fn bump_be_u128_increments_and_saturates() {
        assert_eq!(bump_be_u128([0; 16])[15], 1);
        let mut b = [0u8; 16];
        b[15] = 0xFF;
        let r = bump_be_u128(b);
        assert_eq!(r[14], 1);
        assert_eq!(r[15], 0);
        assert_eq!(bump_be_u128([0xFF; 16]), [0xFF; 16]);
    }

    /// With more statements than the per-tick window, successive ticks
    /// must eventually visit ALL of them (the cursor advances and wraps),
    /// so no statement is permanently skipped. This is the regression
    /// guard for the missing-cursor bug: without the cursor, only the
    /// first `max_per_tick` rows in key order were ever refreshed.
    #[test]
    fn cursor_eventually_visits_all_statements() {
        let fx = fixture();
        let now = now_unix_nanos();
        // All rows aged one Fact-half-life so a visit produces a real
        // update (0.9 → ~0.331) — updates are our proxy for "visited".
        let age_ns: u64 = 365 * 86_400 * 1_000_000_000;
        let extracted_at = now.saturating_sub(age_ns);

        let n_rows: u8 = 10;
        let ids: Vec<StatementId> = (0..n_rows)
            .map(|n| {
                seed_statement_with_age(&fx.metadata, n, extracted_at, 0.9, 0, StatementKind::Fact)
            })
            .collect();

        // Window of 3 rows/tick, jump straight to target (no clamp).
        let worker =
            ConfidenceSweepWorker::new(fx.stores.clone()).with_knobs(ConfidenceSweepKnobs {
                max_per_tick: 3,
                min_age_seconds: 0,
                min_drift_for_write: 0.001,
                max_change_per_tick: 0.0,
            });

        // A single tick can only touch the window; it must NOT touch all
        // 10 rows at once.
        let first = futures_lite::future::block_on(worker.tick(&fx.ctx)).unwrap();
        assert!(
            first <= 3,
            "one tick must be bounded by the window, updated {first}",
        );

        // Run enough ticks to cover the table several times over and
        // assert every row has moved off its seeded 0.9 (i.e. was
        // visited at least once).
        for _ in 0..12 {
            let visited = ids
                .iter()
                .filter(|id| (read_confidence(&fx.metadata, **id) - 0.9).abs() > 1e-4)
                .count();
            if visited == ids.len() {
                break;
            }
            let _ = futures_lite::future::block_on(worker.tick(&fx.ctx)).unwrap();
        }

        for id in &ids {
            let c = read_confidence(&fx.metadata, *id);
            assert!(
                (c - 0.9).abs() > 1e-4,
                "statement {id:?} was never visited by the sweep (still {c})",
            );
        }
    }

    #[test]
    fn tick_respects_min_age() {
        let fx = fixture();
        let now = now_unix_nanos();
        // Row extracted 1 hour ago — younger than the default
        // min_age_seconds (1 day).
        let extracted_at = now.saturating_sub(3600 * 1_000_000_000);
        let id =
            seed_statement_with_age(&fx.metadata, 0, extracted_at, 0.9, 0, StatementKind::Fact);
        let before = read_confidence(&fx.metadata, id);

        let worker = ConfidenceSweepWorker::new(fx.stores.clone());
        let updated = futures_lite::future::block_on(worker.tick(&fx.ctx)).unwrap();
        assert_eq!(updated, 0, "young row must not be swept");
        let after = read_confidence(&fx.metadata, id);
        assert!((before - after).abs() < 1e-6);
    }

    /// The decay arithmetic's deciding input is the age of the EVIDENCE,
    /// not the age of the row. Every other test here seeds both ages
    /// equal, so an implementation that aged a row by its own
    /// `extracted_at` would reach the right number by the wrong path and
    /// pass: here the two differ by a year.
    ///
    /// Two rows, one tau of evidence age each, row ages two days apart
    /// from a year apart. Both must land on the same target. A regression
    /// reading `extracted_at` leaves the two-day-old row at 0.9 — its
    /// drift over two days is below `min_drift_for_write` — so it reports
    /// one update instead of two.
    #[test]
    fn the_decay_reads_the_evidence_timestamp_and_not_the_row_age() {
        let fx = fixture();
        let now = now_unix_nanos();
        let tau_ns: u64 = 365 * NS_PER_DAY;

        // Written two days ago, citing evidence of the same instant the
        // year-old row cites: `extracted_at - offset` is `now - tau` for
        // both, so the only difference between them is the row's own age.
        let young_row = seed_statement_with_age(
            &fx.metadata,
            0,
            now.saturating_sub(2 * NS_PER_DAY),
            0.9,
            tau_ns - 2 * NS_PER_DAY,
            StatementKind::Fact,
        );
        // Written a tau ago, citing evidence of its own instant.
        let old_row = seed_statement_with_age(
            &fx.metadata,
            1,
            now.saturating_sub(tau_ns),
            0.9,
            0,
            StatementKind::Fact,
        );

        let worker =
            ConfidenceSweepWorker::new(fx.stores.clone()).with_knobs(ConfidenceSweepKnobs {
                max_per_tick: 64,
                min_age_seconds: 0,
                min_drift_for_write: 0.001,
                max_change_per_tick: 0.0,
            });
        let updated = futures_lite::future::block_on(worker.tick(&fx.ctx)).unwrap();
        assert_eq!(
            updated, 2,
            "a row whose evidence has aged must be swept however recently the row was written",
        );

        // One evidence entry, so the noisy-OR is the weighted entry itself.
        let expected = 0.9 * (-1.0_f32).exp();
        let young = read_confidence(&fx.metadata, young_row);
        let old = read_confidence(&fx.metadata, old_row);
        assert!(
            (young - expected).abs() < 5e-3,
            "a two-day-old row with tau-old evidence decayed to {young}, expected ~{expected}",
        );
        assert!(
            (old - expected).abs() < 5e-3,
            "a tau-old row with tau-old evidence decayed to {old}, expected ~{expected}",
        );
        assert!(
            (young - old).abs() < 1e-4,
            "two rows citing evidence of the same age landed apart ({young} vs {old}), \
             so something other than the evidence timestamp decided",
        );
    }

    /// The tau is chosen by the statement's KIND, and the Preference tau
    /// is the shorter one. One evidence age, two kinds, two targets — so
    /// a regression that applied one tau to every kind cannot reach both
    /// numbers.
    #[test]
    fn the_decay_tau_is_chosen_by_the_statement_kind() {
        let fx = fixture();
        let now = now_unix_nanos();
        let sixty_days = 60 * NS_PER_DAY;
        let at = now.saturating_sub(sixty_days);

        let preference =
            seed_statement_with_age(&fx.metadata, 0, at, 0.9, 0, StatementKind::Preference);
        let fact = seed_statement_with_age(&fx.metadata, 1, at, 0.9, 0, StatementKind::Fact);

        let worker =
            ConfidenceSweepWorker::new(fx.stores.clone()).with_knobs(ConfidenceSweepKnobs {
                max_per_tick: 64,
                min_age_seconds: 0,
                min_drift_for_write: 0.001,
                max_change_per_tick: 0.0,
            });
        assert_eq!(
            futures_lite::future::block_on(worker.tick(&fx.ctx)).unwrap(),
            2,
        );

        // 60 days IS the Preference tau, so its evidence is down to 1/e;
        // the same age against the 365-day fact tau is exp(-60/365).
        let expected_preference = 0.9 * (-1.0_f32).exp();
        let expected_fact = 0.9 * (-60.0_f32 / 365.0).exp();
        let got_preference = read_confidence(&fx.metadata, preference);
        let got_fact = read_confidence(&fx.metadata, fact);
        assert!(
            (got_preference - expected_preference).abs() < 5e-3,
            "Preference at its own tau decayed to {got_preference}, expected ~{expected_preference}",
        );
        assert!(
            (got_fact - expected_fact).abs() < 5e-3,
            "Fact at 60 days decayed to {got_fact}, expected ~{expected_fact}",
        );
        assert!(
            got_fact > got_preference,
            "a Preference must lose weight faster than a Fact of the same age",
        );
    }

    #[test]
    fn tick_caps_drift_at_max_change() {
        // Seed a Fact whose target drift in one tick is ~0.57 (0.9 →
        // 0.331). Default max_change_per_tick=0.02 — assert the row
        // moves exactly that far.
        let fx = fixture();
        let now = now_unix_nanos();
        let age_ns: u64 = 365 * 86_400 * 1_000_000_000;
        let extracted_at = now.saturating_sub(age_ns);
        let id =
            seed_statement_with_age(&fx.metadata, 0, extracted_at, 0.9, 0, StatementKind::Fact);
        let before = read_confidence(&fx.metadata, id);

        let worker =
            ConfidenceSweepWorker::new(fx.stores.clone()).with_knobs(ConfidenceSweepKnobs {
                max_per_tick: 64,
                min_age_seconds: 0,
                min_drift_for_write: 0.001,
                max_change_per_tick: 0.02,
            });
        let updated = futures_lite::future::block_on(worker.tick(&fx.ctx)).unwrap();
        assert_eq!(updated, 1);
        let after = read_confidence(&fx.metadata, id);
        let diff = (before - after).abs();
        assert!(
            (diff - 0.02).abs() < 1e-3,
            "drift {diff} exceeded max_change_per_tick=0.02",
        );
    }

    #[test]
    fn tick_skips_event_when_decay_disabled() {
        let fx = fixture();
        let now = now_unix_nanos();
        let extracted_at = now.saturating_sub(5 * 365 * 86_400 * 1_000_000_000);
        let id =
            seed_statement_with_age(&fx.metadata, 0, extracted_at, 0.9, 0, StatementKind::Event);
        let before = read_confidence(&fx.metadata, id);

        let worker =
            ConfidenceSweepWorker::new(fx.stores.clone()).with_knobs(ConfidenceSweepKnobs {
                max_per_tick: 64,
                min_age_seconds: 0,
                min_drift_for_write: 0.001,
                max_change_per_tick: 0.0,
            });
        let updated = futures_lite::future::block_on(worker.tick(&fx.ctx)).unwrap();
        assert_eq!(updated, 0);
        let after = read_confidence(&fx.metadata, id);
        assert!((before - after).abs() < 1e-6);
    }

    #[test]
    fn tick_clears_metrics_drift_when_no_updates() {
        let fx = fixture();
        // No rows at all — empty sweep.
        let metrics = Arc::new(ConfidenceSweepMetrics::new());
        let worker = ConfidenceSweepWorker::new(fx.stores.clone()).with_metrics(metrics.clone());
        let updated = futures_lite::future::block_on(worker.tick(&fx.ctx)).unwrap();
        assert_eq!(updated, 0);
        let snap = metrics.snapshot();
        assert_eq!(snap.cycles_total, 1);
        assert_eq!(snap.rows_updated_total, 0);
        assert_eq!(snap.last_avg_drift, 0.0);
    }

    // env-override parsing is tested once in crate::env.

    // Use the suppressed helper to satisfy clippy's dead-code check
    // when integration tests are compiled but unused.
    #[test]
    fn unused_helpers_compile() {
        let e = evidence_entry(1, 0.5, 0);
        assert_eq!(e.confidence(), 0.5);
        let _ = EvidenceOverflowId::new();
        let _ = PredicateId::from(0u32);
    }

    /// Build an evidence-overflow Fact row directly (12 evidence rows,
    /// overflowing the inline cap), age it, and assert the sweep
    /// materialises overflow evidence correctly and recomputes
    /// confidence over the full set.
    #[test]
    fn tick_handles_evidence_overflow() {
        let fx = fixture();
        let now = now_unix_nanos();
        let age_ns: u64 = 365 * 86_400 * 1_000_000_000;
        let extracted_at = now.saturating_sub(age_ns);

        let stmt_id = {
            let wtxn = fx.metadata.statement_write_txn().unwrap();
            let subj = EntityId::new();
            let obj = EntityId::new();
            entity_put_named(
                &wtxn,
                &fixture_entity_keys(),
                __ts(),
                &Entity::new_active(
                    subj,
                    EntityType::PERSON_ID,
                    "Subject".into(),
                    "subject".into(),
                    extracted_at,
                ),
                Some(FIXTURE_SUBJECT),
                SessionId::DEFAULT,
                MemoryId::pack(1, SessionId::DEFAULT.into(), 0),
                extracted_at,
            )
            .unwrap();
            entity_put_named(
                &wtxn,
                &fixture_entity_keys(),
                __ts(),
                &Entity::new_active(
                    obj,
                    EntityType::PERSON_ID,
                    "Object".into(),
                    "object".into(),
                    extracted_at,
                ),
                Some(FIXTURE_SUBJECT),
                SessionId::DEFAULT,
                MemoryId::pack(1, SessionId::DEFAULT.into(), 0),
                extracted_at,
            )
            .unwrap();
            let pred = predicate_intern_or_get(
                &wtxn,
                brain_metadata::DeclScope::base("test"),
                "p_overflow",
                0,
                extracted_at,
            )
            .unwrap();

            // 12 evidence rows — overflow.
            let entries: Vec<EvidenceEntry> = (0..12)
                .map(|i| {
                    EvidenceEntry::from_parts(
                        seed_evidence_memory(
                            &wtxn,
                            u32::from(i as u16).saturating_add(1),
                            extracted_at,
                        ),
                        brain_core::SourceGroup::from_group_id(1),
                        0.5,
                        extracted_at,
                        ExtractorId::from(0),
                    )
                })
                .collect();
            let overflow_id =
                allocate_evidence_overflow(&wtxn, __ts(), &entries, extracted_at).unwrap();
            let evidence = EvidenceRef::Overflow(overflow_id);

            let stmt_id = StatementId::new();
            let s = Statement::new_root(
                stmt_id,
                StatementKind::Fact,
                SubjectRef::Entity(subj),
                pred,
                StatementObject::Entity(obj),
                Polarity::Affirmed,
                TrustTier::Observed,
                WriterChannel::first_party(1),
                0.9, // intentionally stale: sweep should recompute lower
                evidence,
                ExtractorId::from(0),
                extracted_at,
                1,
            );
            let id = statement_create(
                &wtxn,
                __ts(),
                brain_core::SessionId::DEFAULT,
                &s,
                extracted_at,
            )
            .unwrap();
            wtxn.commit().unwrap();
            id
        };

        let worker =
            ConfidenceSweepWorker::new(fx.stores.clone()).with_knobs(ConfidenceSweepKnobs {
                max_per_tick: 64,
                min_age_seconds: 0,
                min_drift_for_write: 0.001,
                max_change_per_tick: 0.0,
            });
        let updated = futures_lite::future::block_on(worker.tick(&fx.ctx)).unwrap();
        assert_eq!(updated, 1, "overflow-evidence row should be updated");
        let new = read_confidence(&fx.metadata, stmt_id);
        // Sanity: 12 evidence rows at c=0.5 with a Fact 1/e decay
        // factor give a noisy-OR that is well above the original 0.9
        // (more independent evidence → higher aggregate even with
        // decay). The exact value depends on the decay form; here we
        // assert the worker wrote a recomputed value distinct from
        // the seeded 0.9.
        assert!(
            (new - 0.9).abs() > 0.001,
            "overflow evidence was not recomputed (still {new})",
        );
    }
}
