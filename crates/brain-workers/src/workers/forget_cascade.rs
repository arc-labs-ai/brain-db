//! FORGET cascade worker.
//!
//! Triggered by the writer's `submit(Write)` post-commit fan-out for
//! every `Phase::Tombstone(Memory)` (soft or hard). The worker drains
//! `ForgetCascadeJob`s from its `flume::Receiver` and walks dependent
//! statements + edges via
//! [`brain_metadata::cascade::cascade_forget_to_statements`] and
//! [`brain_metadata::cascade::cascade_forget_to_edges`].
//!
//! Per Rule 3 the cascade must, for every statement
//! whose `evidence_inline` cites the forgotten memory:
//!
//! 1. Drop the forgotten memory from the evidence list.
//! 2. Re-derive `confidence` via noisy-OR over the remaining evidence
//!    (`brain_core::aggregate_confidence`).
//! 3. If the inline list becomes empty AND no overflow row exists AND
//!    the recomputed confidence is below the cascade threshold,
//!    tombstone the statement with reason `SourceMemoryForgotten`
//!    (supersede-with-null sentinel).
//! 4. Otherwise persist the shrunken row — the statement stays
//!    queryable for audit at its reduced confidence.
//!
//! The cascade also unlinks substrate / mention edges anchored at the
//! forgotten memory and tombstones typed relations whose sole evidence
//! was that memory; multi-evidence relations just drop the evidence
//! entry.
//!
//! ## Soft vs hard
//!
//! Both soft and hard FORGET enqueue the cascade. Rule 3.1 explicitly
//! flags soft-tombstoned memories for re-derivation as soon as the
//! tombstone lands — readers should not see a statement at full
//! confidence backed by a memory the user already forgot, even during
//! the 7-day grace window. The slot-reclamation worker is a separate
//! sweep that operates against the eventual byte-zero; it does NOT
//! enqueue the cascade today (a known gap; see plan W1.5).
//!
//! ## The entity half
//!
//! A forgotten memory's entity **citations** move with its text, in the
//! same transaction as the statement and edge cascade. Until they do,
//! the entity goes on rendering a name derived from a memory the tenant
//! believes is forgotten, and the row can never reach the state the
//! entity lifecycle collects on.
//!
//! The archive is a state and not a removal: citation rows and their
//! indexes stay, so the forward pass is reversible and the memory's
//! citation index still names every row it archived. That index is what
//! the revert replays — the undo journal carries only the values the
//! forward pass destroyed, and an archive destroys none.
use redb::ReadableTable;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::time::{Duration, Instant};

use brain_index::statement_question_hnsw::StatementQuestionHnswIndex;
use brain_metadata::cascade::{
    cascade_forget_to_edges, cascade_forget_to_statements, cascade_revert_forget, UndoWriteCtx,
    DEFAULT_CASCADE_CONFIDENCE_THRESHOLD,
};
use brain_metadata::{entity_forget_memory, entity_forget_revert};
use brain_ops::{ForgetCascadeJob, ForgetCascadeKind, ForgetCascadeMetrics, ForgetCascadeMode};
use parking_lot::RwLock;

use crate::workers::slot_reclaim::DEFAULT_FORGET_GRACE;

use crate::config::{WorkerConfig, WorkerKind};
use crate::context::WorkerContext;
use crate::error::WorkerError;
use crate::worker::Worker;

/// Stable identifier for the forget cascade worker.
pub const WORKER_ID: &str = "forget_cascade";

/// Per-cascade-job wall-time cap. Heavily-referenced memories
/// produce continuation jobs (post-v1).
pub const PER_JOB_BATCH_CAP: usize = 256;

/// The `(namespace, space)` scope of a memory, read from its row.
///
/// Every half of a cascade is scope-bounded: the edge cascade reaches
/// only this tenant's typed relations, and the mention archive only this
/// tenant's mentions. A memory whose row is already gone has no scope to
/// read, and the system scope reaches no tenant's rows.
fn memory_scope(
    wtxn: &redb::WriteTransaction,
    memory_id: brain_core::MemoryId,
) -> brain_metadata::RowScope {
    use brain_metadata::tables::memory::MEMORIES_TABLE;
    use redb::ReadableTable;
    wtxn.open_table(MEMORIES_TABLE)
        .ok()
        .and_then(|t| {
            t.get(&memory_id.to_be_bytes()).ok().flatten().map(|g| {
                let m = g.value();
                brain_metadata::RowScope::from_bytes(m.namespace_id, m.space_id_bytes)
            })
        })
        .unwrap_or_else(|| {
            brain_metadata::RowScope::from_bytes(brain_core::NamespaceId::SYSTEM.raw(), [0u8; 16])
        })
}

pub struct ForgetCascadeWorker {
    config: WorkerConfig,
    queue: flume::Receiver<ForgetCascadeJob>,
    confidence_threshold: f32,
    /// Tombstone-grace window. Stamped onto each soft-FORGET undo record
    /// as `forgot_at + grace_period` so slot reclamation can reap expired
    /// undo rows; must match the [`crate::workers::slot_reclaim`] window so
    /// undo validity and slot reclamation coincide.
    grace_period: Duration,
    metrics: Arc<ForgetCascadeMetrics>,
    /// Per-shard question-bridge pool. When wired, every statement a cascade
    /// tombstones has its question points tombstoned so the pool stops spending
    /// probe slots on it. `None` on a shard with no bridge, where there are no
    /// probe slots to reclaim.
    question_bridge: Option<Arc<RwLock<StatementQuestionHnswIndex>>>,
}

impl ForgetCascadeWorker {
    /// Wire up the worker. The matching `flume::Sender` must be
    /// installed on the writer via
    /// `RealWriterHandle::set_forget_cascade_sender` before any FORGET
    /// runs; otherwise the cascade queue stays empty and statements
    /// citing forgotten memories remain at their pre-FORGET confidence.
    #[must_use]
    pub fn new(queue: flume::Receiver<ForgetCascadeJob>) -> Self {
        Self {
            config: WorkerConfig::defaults_for(WorkerKind::ForgetCascade),
            queue,
            confidence_threshold: DEFAULT_CASCADE_CONFIDENCE_THRESHOLD,
            grace_period: DEFAULT_FORGET_GRACE,
            metrics: Arc::new(ForgetCascadeMetrics::new()),
            question_bridge: None,
        }
    }

    /// Override the tombstone-grace window used to stamp undo records.
    #[must_use]
    pub fn with_grace_period(mut self, d: Duration) -> Self {
        self.grace_period = d;
        self
    }

    #[must_use]
    pub fn with_config(mut self, cfg: WorkerConfig) -> Self {
        self.config = cfg;
        self
    }

    #[must_use]
    pub fn with_confidence_threshold(mut self, threshold: f32) -> Self {
        self.confidence_threshold = threshold;
        self
    }

    /// Install the shared metric handle. Production uses the same
    /// `Arc<ForgetCascadeMetrics>` it handed to the writer via
    /// `RealWriterHandle::set_forget_cascade_metrics`; tests pass a
    /// fresh instance.
    #[must_use]
    pub fn with_metrics(mut self, metrics: Arc<ForgetCascadeMetrics>) -> Self {
        self.metrics = metrics;
        self
    }

    /// Wire the per-shard question-bridge pool. Without this call a cascade
    /// tombstones statements in redb but leaves their question points spending
    /// probe slots until the shard restarts.
    #[must_use]
    pub fn with_question_bridge(mut self, bridge: Arc<RwLock<StatementQuestionHnswIndex>>) -> Self {
        self.question_bridge = Some(bridge);
        self
    }

    #[must_use]
    pub fn metrics(&self) -> Arc<ForgetCascadeMetrics> {
        self.metrics.clone()
    }

    /// Current queue depth — surfaces in metrics + tests.
    #[must_use]
    pub fn queue_depth(&self) -> usize {
        self.queue.len()
    }

    /// Grace-expiry instant (unix nanos) stamped onto a soft-FORGET's undo
    /// records: `forgot_at + grace_period`, saturating.
    fn grace_expiry_unix_nanos(&self, forgot_at_unix_nanos: u64) -> u64 {
        let grace_ns = u64::try_from(self.grace_period.as_nanos()).unwrap_or(u64::MAX);
        forgot_at_unix_nanos.saturating_add(grace_ns)
    }

    async fn drive_one_batch(&self, ctx: &WorkerContext) -> Result<usize, WorkerError> {
        let mut processed = 0usize;
        let started = Instant::now();
        while processed < self.config.batch_size {
            if ctx.is_shutdown() || started.elapsed() >= self.config.max_runtime {
                break;
            }
            let job = match self.queue.try_recv() {
                Ok(j) => j,
                Err(flume::TryRecvError::Empty) => break,
                Err(flume::TryRecvError::Disconnected) => {
                    tracing::debug!(
                        target: "brain_workers::forget_cascade",
                        "cascade sender disconnected; worker idling"
                    );
                    break;
                }
            };
            match job.kind {
                ForgetCascadeKind::Apply => self.apply_job(ctx, &job)?,
                ForgetCascadeKind::Revert => self.revert_job(ctx, &job)?,
            }
            processed += 1;
        }
        Ok(processed)
    }

    /// Forward cascade (soft or hard). A soft FORGET journals undo records
    /// so [`Self::revert_job`] can reverse it within grace; a hard FORGET
    /// journals nothing (irreversible privacy escape hatch).
    fn apply_job(&self, ctx: &WorkerContext, job: &ForgetCascadeJob) -> Result<(), WorkerError> {
        // Use the FORGET wall-clock as `now` for the noisy-OR recompute. A
        // cascade running minutes after the FORGET must re-derive against
        // the FORGET timestamp, not the drain time — otherwise drain-
        // latency variance would produce different confidences for the same
        // input, and a FORGET stuck in a backlog would silently age every
        // surviving evidence entry by the queue dwell time.
        let now_ns = job.forgot_at_unix_nanos.max(1);
        // Soft FORGET is reversible within grace, so it journals undo
        // records; hard FORGET writes none.
        let undo = match job.mode {
            ForgetCascadeMode::Soft => Some(UndoWriteCtx {
                grace_expiry_unix_nanos: self.grace_expiry_unix_nanos(now_ns),
            }),
            ForgetCascadeMode::Hard => None,
        };
        let metadata = ctx
            .ops
            .executor
            .stores
            .sweep_targets()
            .into_iter()
            .find(|store| {
                store
                    .read_txn()
                    .ok()
                    .and_then(|rtxn| {
                        rtxn.open_table(brain_metadata::tables::memory::MEMORIES_TABLE)
                            .ok()
                            .map(|t| t.get(&job.memory_id.to_be_bytes()).ok().flatten().is_some())
                    })
                    .unwrap_or(false)
            })
            .ok_or_else(|| {
                WorkerError::Internal(format!("cascade memory {:?} not found", job.memory_id))
            })?;
        let wtxn = metadata
            .write_txn()
            .map_err(|e| WorkerError::Internal(format!("cascade write_txn: {e}")))?;
        let stmt_summary = cascade_forget_to_statements(
            &wtxn,
            job.memory_id,
            self.confidence_threshold,
            PER_JOB_BATCH_CAP,
            now_ns,
            undo,
        )
        .map_err(|e| WorkerError::Internal(format!("cascade: {e}")))?;
        // Same wtxn: drop substrate / mention edges anchored at the
        // forgotten memory and tombstone typed relations whose sole
        // evidence was that memory. Splitting these would leave a dangling
        // edge / orphan relation past the FORGET visibility boundary if the
        // second txn failed.
        let cascade_scope = memory_scope(&wtxn, job.memory_id);
        // The memory's entity mentions move with its text. A read renders
        // an entity from its live mentions, so until these are archived
        // the entity names itself from a memory the tenant believes is
        // forgotten, and no pass can collect the row.
        //
        // Before the edge cascade: the relation rows this archives are
        // the ones the memory's `RELATION_BY_EVIDENCE` entries name, and
        // the edge cascade removes those entries.
        //
        // A store with no entity key source is in the state a purged
        // space is in — no tag is computable and no mention is readable,
        // so the entity already renders no name and there is nothing to
        // withdraw.
        let entity_report = match metadata.entity_keys() {
            Ok(keys) => Some(
                entity_forget_memory(&wtxn, keys, cascade_scope, job.memory_id)
                    .map_err(|e| WorkerError::Internal(format!("cascade mentions: {e}")))?,
            ),
            Err(_) => None,
        };
        let edge_summary =
            cascade_forget_to_edges(&wtxn, cascade_scope, job.memory_id, now_ns, undo)
                .map_err(|e| WorkerError::Internal(format!("cascade edges: {e}")))?;
        wtxn.commit()
            .map_err(|e| WorkerError::Internal(format!("cascade commit: {e}")))?;

        self.metrics.add_job_processed();
        self.metrics
            .add_statements_evidence_dropped(stmt_summary.evidence_dropped);
        self.metrics
            .add_statements_tombstoned(stmt_summary.tombstoned_statement_ids.len() as u64);
        self.metrics
            .add_statements_kept_stale(stmt_summary.kept_stale);
        self.metrics
            .add_relations_tombstoned(edge_summary.relations_tombstoned);
        self.metrics
            .add_relations_evidence_dropped(edge_summary.relations_evidence_dropped);
        self.metrics
            .add_edges_unlinked(edge_summary.substrate_unlinked);

        // Every statement this cascade tombstoned stops being a recall probe
        // target. A statement whose evidence only shrank stays current and
        // keeps its points. Post-commit only: a cascade that failed to commit
        // must leave a live statement probeable.
        let question_points_retired = match self.question_bridge.as_ref() {
            Some(bridge) => crate::workers::question_bridge::retire_question_points(
                bridge,
                &stmt_summary.tombstoned_statement_ids,
            ),
            None => 0,
        };

        // Counts only. An entity's rendered name is tenant payload and
        // never reaches a log.
        tracing::debug!(
            target: "brain_workers::forget_cascade",
            memory_id = ?job.memory_id,
            mode = ?job.mode,
            scanned = stmt_summary.scanned,
            evidence_dropped = stmt_summary.evidence_dropped,
            kept_stale = stmt_summary.kept_stale,
            tombstoned = stmt_summary.tombstoned_statement_ids.len(),
            question_points_retired,
            substrate_unlinked = edge_summary.substrate_unlinked,
            relations_tombstoned = edge_summary.relations_tombstoned,
            relations_evidence_dropped = edge_summary.relations_evidence_dropped,
            mentions_archived = entity_report.as_ref().map_or(0, |r| r.archived_mentions),
            entities_unnamed = entity_report.as_ref().map_or(0, |r| r.unnamed.len()),
            "cascade applied",
        );
        Ok(())
    }

    /// Revert cascade — reverse a soft FORGET by replaying its undo log.
    /// The executor deletes each consumed undo row in-txn, so a re-run
    /// (crash-replay or a follow-up cycle draining a large batch) is a
    /// structural no-op.
    fn revert_job(&self, ctx: &WorkerContext, job: &ForgetCascadeJob) -> Result<(), WorkerError> {
        let now_ns = job.forgot_at_unix_nanos.max(1);
        let metadata = ctx
            .ops
            .executor
            .stores
            .sweep_targets()
            .into_iter()
            .find(|store| {
                store
                    .read_txn()
                    .ok()
                    .and_then(|rtxn| {
                        rtxn.open_table(brain_metadata::tables::memory::MEMORIES_TABLE)
                            .ok()
                            .map(|t| t.get(&job.memory_id.to_be_bytes()).ok().flatten().is_some())
                    })
                    .unwrap_or(false)
            })
            .ok_or_else(|| {
                WorkerError::Internal(format!("revert memory {:?} not found", job.memory_id))
            })?;
        let wtxn = metadata
            .write_txn()
            .map_err(|e| WorkerError::Internal(format!("revert write_txn: {e}")))?;
        let scope = {
            use redb::ReadableTable;
            let table = wtxn
                .open_table(brain_metadata::tables::memory::MEMORIES_TABLE)
                .map_err(|e| WorkerError::Internal(format!("revert memory table: {e}")))?;
            let row = table
                .get(&job.memory_id.to_be_bytes())
                .map_err(|e| WorkerError::Internal(format!("revert memory read: {e}")))?
                .ok_or_else(|| {
                    WorkerError::Internal(format!("revert memory {:?} not found", job.memory_id))
                })?;
            let row = row.value();
            brain_metadata::RowScope::from_bytes(row.namespace_id, row.space_id_bytes)
        };
        let summary = cascade_revert_forget(&wtxn, scope, job.memory_id, now_ns, PER_JOB_BATCH_CAP)
            .map_err(|e| WorkerError::Internal(format!("revert: {e}")))?;
        // The archived mentions come back with the statements and
        // relations. A restore that left them archived would hand back a
        // live memory whose entity still renders no name derived from it
        // — a half-restored state, inside a window whose whole promise is
        // that the forget is reversible.
        //
        // After the statement and relation revert: the relation rows this
        // un-archives are the ones the revert puts back into
        // `RELATION_BY_EVIDENCE`. The mention set is the memory's own
        // mention index, which the forward pass left intact.
        let entity_report = entity_forget_revert(&wtxn, scope, job.memory_id)
            .map_err(|e| WorkerError::Internal(format!("revert mentions: {e}")))?;
        wtxn.commit()
            .map_err(|e| WorkerError::Internal(format!("revert commit: {e}")))?;

        self.metrics.add_revert_job_processed();
        self.metrics
            .add_revert_statements_reverted(summary.statements_reverted);
        self.metrics
            .add_revert_statements_untombstoned(summary.statements_untombstoned);
        self.metrics
            .add_revert_relations_reverted(summary.relations_reverted);
        self.metrics
            .add_revert_relations_untombstoned(summary.relations_untombstoned);

        // Counts only. An entity's rendered name is tenant payload and
        // never reaches a log.
        tracing::debug!(
            target: "brain_workers::forget_cascade",
            memory_id = ?job.memory_id,
            scanned = summary.scanned,
            statements_reverted = summary.statements_reverted,
            statements_untombstoned = summary.statements_untombstoned,
            relations_reverted = summary.relations_reverted,
            relations_untombstoned = summary.relations_untombstoned,
            mentions_restored = entity_report.archived_mentions,
            skipped = summary.skipped,
            "cascade reverted",
        );
        Ok(())
    }
}

impl Worker for ForgetCascadeWorker {
    fn name(&self) -> &'static str {
        WorkerKind::ForgetCascade.name()
    }
    fn kind(&self) -> WorkerKind {
        WorkerKind::ForgetCascade
    }
    fn config(&self) -> WorkerConfig {
        self.config.clone()
    }
    fn run_cycle<'a>(
        &'a self,
        ctx: &'a WorkerContext,
    ) -> Pin<Box<dyn Future<Output = Result<usize, WorkerError>> + 'a>> {
        Box::pin(self.drive_one_batch(ctx))
    }
}

#[cfg(test)]
mod tests {
    use redb::ReadableTable;
    fn __ts() -> brain_metadata::RowScope {
        brain_metadata::RowScope::from_bytes(brain_core::NamespaceId::SYSTEM.raw(), [0xA1; 16])
    }

    use super::*;
    use brain_core::{
        Entity, EntityType, EvidenceEntry, EvidenceRef, PredicateId, Statement, StatementId,
        StatementKind, StatementObject, StatementValue, SubjectRef,
    };
    use brain_core::{EntityId, ExtractorId as CoreExtractorId, MemoryId, MemoryKind, SessionId};
    use brain_metadata::entity::ops::normalize_name;
    use brain_metadata::schema::predicate::predicate_intern;
    use brain_metadata::statement::{statement_create, statements_citing_memory};
    use brain_metadata::tables::memory::{memory_scope_index_put, MemoryMetadata};
    use brain_metadata::tables::statement::STATEMENTS_TABLE;
    use brain_metadata::MetadataDb;
    use brain_ops::ForgetCascadeMode;
    use smallvec::SmallVec;
    use tempfile::TempDir;

    const NOW: u64 = 1_700_000_000_000_000_000;

    fn open_db() -> (TempDir, MetadataDb) {
        let dir = TempDir::new().unwrap();
        let db = MetadataDb::open(dir.path().join("md.redb")).unwrap();
        (dir, db)
    }

    fn seed_memory(db: &mut MetadataDb, memory_id: MemoryId) {
        let scope = __ts();
        let row = MemoryMetadata::new_active(
            memory_id,
            scope.namespace(),
            scope.space(),
            SessionId::DEFAULT,
            /* arena_slot */ memory_id.slot(),
            memory_id.version(),
            None,
            brain_core::TrustTier::Observed,
            MemoryKind::Episodic,
            [0u8; 16],
            /* salience */ 0.5,
            /* text_len */ 16,
            NOW,
        );
        let wtxn = db.write_txn().unwrap();
        {
            let mut t = wtxn
                .open_table(brain_metadata::tables::memory::MEMORIES_TABLE)
                .unwrap();
            t.insert(&memory_id.to_be_bytes(), row).unwrap();
        }
        memory_scope_index_put(
            &wtxn,
            scope.namespace_id,
            scope.space_id_bytes,
            memory_id.to_be_bytes(),
        )
        .unwrap();
        wtxn.commit().unwrap();
    }

    fn make_entity(db: &mut MetadataDb, name: &str) -> EntityId {
        let id = EntityId::new();
        let e = Entity::new_active(
            id,
            EntityType::PERSON_ID,
            name.into(),
            normalize_name(name),
            NOW,
        );
        let wtxn = db.write_txn().unwrap();
        brain_metadata::entity::ops::entity_put_named(
            &wtxn,
            &brain_metadata::tables::entity_mention::fixture_entity_keys(),
            __ts(),
            &e,
            Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT),
            brain_core::SessionId::DEFAULT,
            brain_core::MemoryId::from_raw(1),
            1,
        )
        .unwrap();
        wtxn.commit().unwrap();
        id
    }

    fn intern_pred(db: &mut MetadataDb, name: &str) -> PredicateId {
        let wtxn = db.write_txn().unwrap();
        let id = predicate_intern(
            &wtxn,
            brain_metadata::DeclScope::base("test"),
            name,
            Some(StatementKind::Fact),
            /* object: Value */ 2,
            /* schema_version */ 1,
            "",
            false,
            NOW,
        )
        .unwrap();
        wtxn.commit().unwrap();
        id
    }

    fn seed_statement(
        db: &mut MetadataDb,
        predicate: PredicateId,
        subject: EntityId,
        evidence: Vec<(MemoryId, f32)>,
    ) -> StatementId {
        let entries: Vec<EvidenceEntry> = evidence
            .iter()
            .map(|(mid, c)| {
                EvidenceEntry::from_parts(
                    *mid,
                    brain_core::SourceGroup::from_group_id(1),
                    *c,
                    NOW,
                    CoreExtractorId::from(0),
                )
            })
            .collect();
        // Statement-level confidence reflects the seeded inline list so
        // re-derivation after FORGET is observably different (the
        // assertion would be hollow if the row already stored the
        // post-cascade value).
        let stmt_conf = if entries.is_empty() {
            0.0
        } else {
            entries.iter().map(|e| e.confidence()).sum::<f32>() / entries.len() as f32
        };
        let id = StatementId::new();
        let mut s = Statement::new_root(
            id,
            StatementKind::Fact,
            SubjectRef::Entity(subject),
            predicate,
            StatementObject::Value(StatementValue::Text("placeholder".into())),
            brain_core::Polarity::Affirmed,
            brain_core::TrustTier::Asserted,
            brain_core::WriterChannel::first_party(1),
            stmt_conf,
            EvidenceRef::Inline(Box::new(SmallVec::from_vec(entries))),
            CoreExtractorId::from(0),
            NOW,
            1,
        );
        s.confidence = stmt_conf;
        let wtxn = db.write_txn().unwrap();
        statement_create(&wtxn, __ts(), brain_core::SessionId::DEFAULT, &s, NOW).unwrap();
        wtxn.commit().unwrap();
        id
    }

    fn statement_confidence(db: &MetadataDb, stmt_id: StatementId) -> Option<f32> {
        let rtxn = db.read_txn().ok()?;
        let t = rtxn.open_table(STATEMENTS_TABLE).ok()?;
        let row = t.get(&stmt_id.to_bytes()).ok().flatten()?.value();
        Some(row.confidence)
    }

    fn statement_evidence_len(db: &MetadataDb, stmt_id: StatementId) -> Option<usize> {
        let rtxn = db.read_txn().ok()?;
        let t = rtxn.open_table(STATEMENTS_TABLE).ok()?;
        let row = t.get(&stmt_id.to_bytes()).ok().flatten()?.value();
        Some(row.evidence_inline.len())
    }

    fn statement_is_tombstoned(db: &MetadataDb, stmt_id: StatementId) -> bool {
        let Ok(rtxn) = db.read_txn() else {
            return false;
        };
        let Ok(t) = rtxn.open_table(STATEMENTS_TABLE) else {
            return false;
        };
        let row = t.get(&stmt_id.to_bytes());
        match row {
            Ok(Some(g)) => g.value().is_tombstoned(),
            _ => false,
        }
    }

    /// Drive the cascade pipeline in-process: enqueue + drain via the
    /// metadata helpers directly (the worker's `Worker::run_cycle`
    /// requires a full `WorkerContext` we don't spin up for unit
    /// tests). Mirrors `drive_one_batch`'s wtxn shape.
    fn drive_cascade(
        db: &mut MetadataDb,
        job: ForgetCascadeJob,
        threshold: f32,
    ) -> brain_metadata::cascade::CascadeSummary {
        // Mirror the worker's soft/hard undo decision: soft journals undo
        // records (grace one hour out for tests), hard journals none.
        let undo = match job.mode {
            ForgetCascadeMode::Soft => Some(UndoWriteCtx {
                grace_expiry_unix_nanos: job.forgot_at_unix_nanos + 3_600_000_000_000,
            }),
            ForgetCascadeMode::Hard => None,
        };
        let wtxn = db.write_txn().unwrap();
        let stmt_summary = cascade_forget_to_statements(
            &wtxn,
            job.memory_id,
            threshold,
            PER_JOB_BATCH_CAP,
            job.forgot_at_unix_nanos,
            undo,
        )
        .unwrap();
        // Before the edge cascade, as in `apply_job`: the relation rows
        // the mention archive reaches are the ones the edge cascade's
        // `RELATION_BY_EVIDENCE` entries name.
        entity_forget_memory(&wtxn, &fixture_keys(), __ts(), job.memory_id).unwrap();
        let _edge_summary =
            cascade_forget_to_edges(&wtxn, __ts(), job.memory_id, job.forgot_at_unix_nanos, undo)
                .unwrap();
        wtxn.commit().unwrap();
        stmt_summary
    }

    /// Drive the revert executor in-process, mirroring `revert_job`'s wtxn
    /// shape.
    fn drive_revert(
        db: &mut MetadataDb,
        memory_id: MemoryId,
        now_unix_nanos: u64,
    ) -> brain_metadata::cascade::RevertSummary {
        let wtxn = db.write_txn().unwrap();
        let summary =
            cascade_revert_forget(&wtxn, __ts(), memory_id, now_unix_nanos, PER_JOB_BATCH_CAP)
                .unwrap();
        // After the statement and relation revert, as in `revert_job`.
        entity_forget_revert(&wtxn, __ts(), memory_id).unwrap();
        wtxn.commit().unwrap();
        summary
    }

    /// The fixture key source every entity in these tests is sealed
    /// under. Fixed, not random, so a tag computed in one transaction
    /// matches one computed in the next.
    fn fixture_keys() -> brain_metadata::InMemoryEntityKeys {
        brain_metadata::tables::entity_mention::fixture_entity_keys()
    }

    /// An entity whose only mention comes from `memory`, recorded at
    /// `at`. `make_entity` pins its mention to one memory, which is the
    /// wrong shape for a test about which memory a name came from.
    fn entity_named_by(db: &mut MetadataDb, name: &str, memory: MemoryId, at: u64) -> EntityId {
        let id = EntityId::new();
        let e = Entity::new_active(
            id,
            EntityType::PERSON_ID,
            name.into(),
            normalize_name(name),
            NOW,
        );
        let wtxn = db.write_txn().unwrap();
        brain_metadata::entity::ops::entity_put_named(
            &wtxn,
            &fixture_keys(),
            __ts(),
            &e,
            Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT),
            SessionId::DEFAULT,
            memory,
            at,
        )
        .unwrap();
        wtxn.commit().unwrap();
        id
    }

    /// A second memory's spelling of an entity that already exists.
    fn mention_from(db: &mut MetadataDb, id: EntityId, memory: MemoryId, at: u64, spelling: &str) {
        mention_from_session(db, id, memory, at, SessionId::DEFAULT, spelling);
    }

    fn mention_from_session(
        db: &mut MetadataDb,
        id: EntityId,
        memory: MemoryId,
        at: u64,
        session: SessionId,
        spelling: &str,
    ) {
        let wtxn = db.write_txn().unwrap();
        brain_metadata::entity_mention_record(
            &wtxn,
            &fixture_keys(),
            id,
            &brain_metadata::MentionWrite::named(
                brain_metadata::tables::entity_mention::FIXTURE_SUBJECT,
                session,
                memory,
                at,
                spelling,
            ),
        )
        .unwrap();
        wtxn.commit().unwrap();
    }

    /// What a read renders the entity's name as: the earliest surviving
    /// **live** mention. `None` is the entity unnamed.
    fn rendered(db: &MetadataDb, id: EntityId) -> Option<String> {
        let rtxn = db.read_txn().unwrap();
        brain_metadata::entity_rendered_name(&rtxn, &fixture_keys(), id)
            .unwrap()
            .map(|n| n.canonical_name)
    }

    /// The name the entity can be restored to, archived mentions
    /// included — what collection tests, and what an un-forget brings
    /// back.
    fn recoverable(db: &MetadataDb, id: EntityId) -> Option<String> {
        let rtxn = db.read_txn().unwrap();
        brain_metadata::entity_recoverable_name(&rtxn, &fixture_keys(), id)
            .unwrap()
            .map(|n| n.canonical_name)
    }

    /// Every stable spelling row of one entity. Archive state belongs to
    /// citations and is read through `citation_rows` below.
    fn mention_rows(db: &MetadataDb, id: EntityId) -> Vec<brain_metadata::EntityMentionRow> {
        let rtxn = db.read_txn().unwrap();
        brain_metadata::entity_mentions(&rtxn, id).unwrap()
    }

    fn citation_rows(
        db: &MetadataDb,
        id: EntityId,
    ) -> Vec<brain_metadata::tables::entity_mention::MentionCitationRow> {
        let rtxn = db.read_txn().unwrap();
        let mut out = Vec::new();
        let citations = rtxn
            .open_table(brain_metadata::tables::entity_mention::ENTITY_MENTION_CITATIONS_TABLE)
            .unwrap();
        for spelling in brain_metadata::entity_mentions(&rtxn, id).unwrap() {
            let (lo, hi) = brain_metadata::tables::entity_mention::citations_for_mention_bounds(
                spelling.key(),
            );
            for entry in citations.range(lo..=hi).unwrap() {
                let (_, row) = entry.unwrap();
                out.push(row.value());
            }
        }
        out
    }

    /// Whether the identity row is still there, which is whether the id
    /// still resolves.
    fn row_exists(db: &MetadataDb, id: EntityId) -> bool {
        let rtxn = db.read_txn().unwrap();
        brain_metadata::entity_identity_get(&rtxn, id)
            .unwrap()
            .is_some()
    }

    /// Whether a spelling still finds a row through the uniqueness
    /// index. A name tag is a keyed digest no data-key destruction
    /// reaches, and its cover is that it dies with the row — so its
    /// absence is the property, not the row's.
    fn resolves_by_name(db: &MetadataDb, name: &str) -> Option<EntityId> {
        let rtxn = db.read_txn().unwrap();
        brain_metadata::entity_lookup_by_name_tag(
            &rtxn,
            &fixture_keys(),
            __ts(),
            EntityType::PERSON_ID,
            name,
        )
        .unwrap()
    }

    /// Close the grace window on one memory: range-delete its archived
    /// mentions and relation rows, then collect every entity left with
    /// neither a recoverable mention nor a readable citation.
    fn expire_grace(db: &mut MetadataDb, memory: MemoryId) -> brain_metadata::CollectionReport {
        let wtxn = db.write_txn().unwrap();
        let report =
            brain_metadata::entity_forget_grace_expire(&wtxn, &fixture_keys(), __ts(), memory)
                .unwrap();
        wtxn.commit().unwrap();
        report
    }

    fn soft_apply(memory_id: MemoryId, at: u64) -> ForgetCascadeJob {
        ForgetCascadeJob {
            memory_id,
            mode: ForgetCascadeMode::Soft,
            kind: ForgetCascadeKind::Apply,
            forgot_at_unix_nanos: at,
        }
    }

    #[test]
    fn enqueue_grows_queue_depth() {
        let (tx, rx) = flume::unbounded::<ForgetCascadeJob>();
        let w = ForgetCascadeWorker::new(rx);
        tx.send(ForgetCascadeJob {
            memory_id: MemoryId::pack(0, 1, 1),
            mode: ForgetCascadeMode::Soft,
            kind: ForgetCascadeKind::Apply,
            forgot_at_unix_nanos: NOW,
        })
        .unwrap();
        assert_eq!(w.queue_depth(), 1);
    }

    #[test]
    fn soft_forget_then_revert_restores_tombstoned_statement() {
        // A soft FORGET tombstones a single-evidence statement
        // (SourceMemoryForgotten) AND journals an undo record; revert must
        // re-attach the evidence, restore confidence, re-add the
        // reverse-index row, and clear the tombstone.
        let (_dir, mut db) = open_db();
        let m = MemoryId::pack(0, 11, 1);
        seed_memory(&mut db, m);
        let pred = intern_pred(&mut db, "prefers_color");
        let subj = make_entity(&mut db, "alice-revert");
        let s = seed_statement(&mut db, pred, subj, vec![(m, 0.9)]);

        let fsummary = drive_cascade(
            &mut db,
            ForgetCascadeJob {
                memory_id: m,
                mode: ForgetCascadeMode::Soft,
                kind: ForgetCascadeKind::Apply,
                forgot_at_unix_nanos: NOW + 1,
            },
            DEFAULT_CASCADE_CONFIDENCE_THRESHOLD,
        );
        assert_eq!(fsummary.tombstoned_statement_ids.len(), 1);
        assert!(statement_is_tombstoned(&db, s));

        let rsummary = drive_revert(&mut db, m, NOW + 2);
        assert_eq!(rsummary.statements_reverted, 1);
        assert_eq!(rsummary.statements_untombstoned, 1);

        assert!(!statement_is_tombstoned(&db, s));
        assert_eq!(statement_evidence_len(&db, s), Some(1));
        let conf = statement_confidence(&db, s).unwrap();
        assert!((conf - 0.9).abs() < 1e-3, "restored confidence {conf}");
        // Reverse-index row restored → the dependent is discoverable again.
        let rtxn = db.read_txn().unwrap();
        assert_eq!(statements_citing_memory(&rtxn, m).unwrap(), vec![s]);
    }

    #[test]
    fn revert_is_idempotent_on_replay() {
        // The undo rows are deleted as they are consumed, so a second
        // revert over the same memory scans nothing and changes nothing.
        let (_dir, mut db) = open_db();
        let m = MemoryId::pack(0, 12, 1);
        seed_memory(&mut db, m);
        let pred = intern_pred(&mut db, "prefers_color");
        let subj = make_entity(&mut db, "alice-idem-revert");
        let s = seed_statement(&mut db, pred, subj, vec![(m, 0.9)]);

        drive_cascade(
            &mut db,
            ForgetCascadeJob {
                memory_id: m,
                mode: ForgetCascadeMode::Soft,
                kind: ForgetCascadeKind::Apply,
                forgot_at_unix_nanos: NOW + 1,
            },
            DEFAULT_CASCADE_CONFIDENCE_THRESHOLD,
        );

        let first = drive_revert(&mut db, m, NOW + 2);
        assert_eq!(first.statements_reverted, 1);

        let second = drive_revert(&mut db, m, NOW + 3);
        assert_eq!(second.scanned, 0);
        assert_eq!(second.statements_reverted, 0);
        assert_eq!(second.statements_untombstoned, 0);
        // Statement remains active after the no-op replay.
        assert!(!statement_is_tombstoned(&db, s));
    }

    #[test]
    fn hard_forget_writes_no_undo_so_revert_is_a_noop() {
        // A hard FORGET is irreversible: it journals no undo records, so a
        // revert finds nothing to replay.
        let (_dir, mut db) = open_db();
        let m = MemoryId::pack(0, 13, 1);
        seed_memory(&mut db, m);
        let pred = intern_pred(&mut db, "prefers_color");
        let subj = make_entity(&mut db, "alice-hard");
        let s = seed_statement(&mut db, pred, subj, vec![(m, 0.9)]);

        drive_cascade(
            &mut db,
            ForgetCascadeJob {
                memory_id: m,
                mode: ForgetCascadeMode::Hard,
                kind: ForgetCascadeKind::Apply,
                forgot_at_unix_nanos: NOW + 1,
            },
            DEFAULT_CASCADE_CONFIDENCE_THRESHOLD,
        );
        assert!(statement_is_tombstoned(&db, s));

        let rsummary = drive_revert(&mut db, m, NOW + 2);
        assert_eq!(rsummary.scanned, 0);
        // Hard forget stays applied — nothing to reverse.
        assert!(statement_is_tombstoned(&db, s));
    }

    #[test]
    fn cascade_finds_statements_citing_forgotten_memory() {
        let (_dir, mut db) = open_db();
        let m = MemoryId::pack(0, 1, 1);
        seed_memory(&mut db, m);
        let pred = intern_pred(&mut db, "prefers_color");
        let subj = make_entity(&mut db, "alice-finds");
        let s = seed_statement(&mut db, pred, subj, vec![(m, 0.8)]);

        // Pre-cascade: the lookup helper returns the dependent.
        {
            let rtxn = db.read_txn().unwrap();
            let dependents = statements_citing_memory(&rtxn, m).unwrap();
            assert_eq!(dependents, vec![s]);
        }

        let summary = drive_cascade(
            &mut db,
            ForgetCascadeJob {
                memory_id: m,
                mode: ForgetCascadeMode::Hard,
                kind: ForgetCascadeKind::Apply,
                forgot_at_unix_nanos: NOW + 1,
            },
            DEFAULT_CASCADE_CONFIDENCE_THRESHOLD,
        );
        // The statement had a single piece of evidence; cascade
        // tombstones it (confidence collapses to 0 < threshold).
        assert_eq!(summary.tombstoned_statement_ids.len(), 1);
        assert!(statement_is_tombstoned(&db, s));
        assert_eq!(statement_evidence_len(&db, s), Some(0));
    }

    #[test]
    fn rederive_with_remaining_evidence_keeps_statement_active() {
        let (_dir, mut db) = open_db();
        let m1 = MemoryId::pack(0, 1, 1);
        let m2 = MemoryId::pack(0, 2, 1);
        seed_memory(&mut db, m1);
        seed_memory(&mut db, m2);
        let pred = intern_pred(&mut db, "prefers_color");
        let subj = make_entity(&mut db, "alice-multi");
        let s = seed_statement(&mut db, pred, subj, vec![(m1, 0.8), (m2, 0.8)]);

        let pre = statement_confidence(&db, s).unwrap();

        let summary = drive_cascade(
            &mut db,
            ForgetCascadeJob {
                memory_id: m1,
                mode: ForgetCascadeMode::Hard,
                kind: ForgetCascadeKind::Apply,
                forgot_at_unix_nanos: NOW + 1,
            },
            DEFAULT_CASCADE_CONFIDENCE_THRESHOLD,
        );
        assert_eq!(summary.evidence_dropped, 1);
        assert_eq!(summary.tombstoned_statement_ids.len(), 0);

        // m1 dropped, m2 remains. Noisy-OR over a single c=0.8 entry
        // with zero age = 0.8 exactly (Fact decay at age 0 = 1.0).
        let post = statement_confidence(&db, s).unwrap();
        assert!(
            (post - 0.8).abs() < 1e-3,
            "expected re-derived confidence ~0.8, got {post} (pre={pre})"
        );
        assert!(!statement_is_tombstoned(&db, s));
        assert_eq!(statement_evidence_len(&db, s), Some(1));
    }

    #[test]
    fn supersede_with_null_when_evidence_empties() {
        // Single evidence; FORGET it; statement loses every evidence
        // pointer. The cascade tombstones with reason
        // `SourceMemoryForgotten` — the supersede-with-null sentinel.
        let (_dir, mut db) = open_db();
        let m = MemoryId::pack(0, 3, 1);
        seed_memory(&mut db, m);
        let pred = intern_pred(&mut db, "prefers_color");
        let subj = make_entity(&mut db, "alice-null");
        let s = seed_statement(&mut db, pred, subj, vec![(m, 0.9)]);

        let summary = drive_cascade(
            &mut db,
            ForgetCascadeJob {
                memory_id: m,
                mode: ForgetCascadeMode::Hard,
                kind: ForgetCascadeKind::Apply,
                forgot_at_unix_nanos: NOW + 1,
            },
            DEFAULT_CASCADE_CONFIDENCE_THRESHOLD,
        );
        assert_eq!(summary.tombstoned_statement_ids.len(), 1);
        assert_eq!(summary.evidence_dropped, 0);

        // The row stays present so audit can walk it; tombstoned + 0
        // evidence + reason set.
        let rtxn = db.read_txn().unwrap();
        let t = rtxn.open_table(STATEMENTS_TABLE).unwrap();
        let row = t.get(&s.to_bytes()).unwrap().unwrap().value();
        assert!(row.is_tombstoned());
        assert!(row.evidence_inline.is_empty());
        assert_eq!(row.is_current, 0);
        assert_eq!(
            row.tombstone_reason,
            brain_core::TombstoneReason::SourceMemoryForgotten.as_u8()
        );
    }

    #[test]
    fn cascade_idempotent_on_replay() {
        // Running the cascade twice on the same forgotten memory must
        // not change the state after the first call. The second pass
        // sees no rows that still cite the memory and is a structural
        // no-op.
        let (_dir, mut db) = open_db();
        let m = MemoryId::pack(0, 4, 1);
        seed_memory(&mut db, m);
        let pred = intern_pred(&mut db, "prefers_color");
        let subj = make_entity(&mut db, "alice-idem");
        let _s = seed_statement(&mut db, pred, subj, vec![(m, 0.7)]);

        let first = drive_cascade(
            &mut db,
            ForgetCascadeJob {
                memory_id: m,
                mode: ForgetCascadeMode::Hard,
                kind: ForgetCascadeKind::Apply,
                forgot_at_unix_nanos: NOW + 1,
            },
            DEFAULT_CASCADE_CONFIDENCE_THRESHOLD,
        );
        assert!(
            first.tombstoned_statement_ids.len() as u64 + first.evidence_dropped + first.kept_stale
                > 0
        );

        let second = drive_cascade(
            &mut db,
            ForgetCascadeJob {
                memory_id: m,
                mode: ForgetCascadeMode::Hard,
                kind: ForgetCascadeKind::Apply,
                forgot_at_unix_nanos: NOW + 2,
            },
            DEFAULT_CASCADE_CONFIDENCE_THRESHOLD,
        );
        assert_eq!(second.evidence_dropped, 0);
        assert_eq!(second.tombstoned_statement_ids.len(), 0);
        assert_eq!(second.kept_stale, 0);
    }

    fn question_pool() -> RwLock<StatementQuestionHnswIndex> {
        RwLock::new(
            StatementQuestionHnswIndex::new(
                brain_index::statement_question_hnsw::statement_question_default_params(),
            )
            .unwrap(),
        )
    }

    fn one_hot(seed: usize) -> [f32; brain_embed::VECTOR_DIM] {
        let mut v = [0.0; brain_embed::VECTOR_DIM];
        v[seed % brain_embed::VECTOR_DIM] = 1.0;
        v
    }

    /// Both slots of `id`, each with its own vector, so every point the
    /// statement owns is independently probeable. Two points never share a
    /// vector: identical vectors make a degenerate graph whose recall is not
    /// reliable enough to assert on.
    fn seed_question_points(
        pool: &RwLock<StatementQuestionHnswIndex>,
        id: StatementId,
        object_vector: &[f32; brain_embed::VECTOR_DIM],
        subject_vector: &[f32; brain_embed::VECTOR_DIM],
    ) {
        let mut idx = pool.write();
        idx.insert(id, brain_core::Slot::Object, object_vector);
        idx.insert(id, brain_core::Slot::Subject, subject_vector);
    }

    fn probeable(
        pool: &RwLock<StatementQuestionHnswIndex>,
        v: &[f32; brain_embed::VECTOR_DIM],
    ) -> Vec<StatementId> {
        pool.read()
            .search(v, 32)
            .expect("question-bridge search")
            .into_iter()
            .map(|(id, _slot, _sim)| id)
            .collect()
    }

    #[test]
    fn a_cascade_names_every_statement_it_tombstoned() {
        let (_dir, mut db) = open_db();
        let m = MemoryId::pack(0, 21, 1);
        seed_memory(&mut db, m);
        let pred = intern_pred(&mut db, "cascade-names");
        let subj = make_entity(&mut db, "cascade-names-subject");
        let stmt = seed_statement(&mut db, pred, subj, vec![(m, 0.9)]);

        let summary = drive_cascade(
            &mut db,
            ForgetCascadeJob {
                memory_id: m,
                mode: ForgetCascadeMode::Hard,
                kind: ForgetCascadeKind::Apply,
                forgot_at_unix_nanos: NOW + 1,
            },
            DEFAULT_CASCADE_CONFIDENCE_THRESHOLD,
        );
        assert_eq!(summary.tombstoned_statement_ids.len(), 1);
        assert_eq!(
            summary.tombstoned_statement_ids,
            vec![stmt],
            "a cascade names the statement it tombstoned"
        );
    }

    #[test]
    fn a_statement_whose_evidence_only_shrank_is_not_named() {
        let (_dir, mut db) = open_db();
        let forgotten = MemoryId::pack(0, 22, 1);
        let surviving = MemoryId::pack(0, 23, 1);
        seed_memory(&mut db, forgotten);
        seed_memory(&mut db, surviving);
        let pred = intern_pred(&mut db, "cascade-shrinks");
        let subj = make_entity(&mut db, "cascade-shrinks-subject");
        let _stmt = seed_statement(
            &mut db,
            pred,
            subj,
            vec![(forgotten, 0.9), (surviving, 0.8)],
        );

        let summary = drive_cascade(
            &mut db,
            ForgetCascadeJob {
                memory_id: forgotten,
                mode: ForgetCascadeMode::Hard,
                kind: ForgetCascadeKind::Apply,
                forgot_at_unix_nanos: NOW + 1,
            },
            DEFAULT_CASCADE_CONFIDENCE_THRESHOLD,
        );
        assert_eq!(summary.evidence_dropped, 1);
        assert_eq!(summary.tombstoned_statement_ids.len(), 0);
        assert!(
            summary.tombstoned_statement_ids.is_empty(),
            "a statement that stays current is not named, so it keeps its \
             question points"
        );
    }

    #[test]
    fn retiring_a_cascades_named_statements_clears_their_question_points() {
        let (_dir, mut db) = open_db();
        let forgotten = MemoryId::pack(0, 24, 1);
        let unrelated = MemoryId::pack(0, 25, 1);
        seed_memory(&mut db, forgotten);
        seed_memory(&mut db, unrelated);
        let pred = intern_pred(&mut db, "cascade-retires");
        let doomed_subject = make_entity(&mut db, "cascade-doomed");
        let survivor_subject = make_entity(&mut db, "cascade-survivor");
        let doomed = seed_statement(&mut db, pred, doomed_subject, vec![(forgotten, 0.9)]);
        let survivor = seed_statement(&mut db, pred, survivor_subject, vec![(unrelated, 0.9)]);

        let pool = question_pool();
        let doomed_object = one_hot(0);
        let doomed_subject_vector = one_hot(1);
        let survivor_object = one_hot(2);
        let survivor_subject_vector = one_hot(3);
        seed_question_points(&pool, doomed, &doomed_object, &doomed_subject_vector);
        seed_question_points(&pool, survivor, &survivor_object, &survivor_subject_vector);

        let summary = drive_cascade(
            &mut db,
            ForgetCascadeJob {
                memory_id: forgotten,
                mode: ForgetCascadeMode::Hard,
                kind: ForgetCascadeKind::Apply,
                forgot_at_unix_nanos: NOW + 1,
            },
            DEFAULT_CASCADE_CONFIDENCE_THRESHOLD,
        );

        let retired = crate::workers::question_bridge::retire_question_points(
            &pool,
            &summary.tombstoned_statement_ids,
        );
        assert_eq!(
            retired, 1,
            "one statement was tombstoned, so one is retired"
        );
        assert!(
            !probeable(&pool, &doomed_object).contains(&doomed),
            "a cascaded statement's object point stops being a probe target"
        );
        assert!(
            !probeable(&pool, &doomed_subject_vector).contains(&doomed),
            "a cascaded statement's subject point stops being a probe target"
        );
        assert!(
            probeable(&pool, &survivor_object).contains(&survivor),
            "a statement the cascade did not touch keeps its object point"
        );
        assert!(
            probeable(&pool, &survivor_subject_vector).contains(&survivor),
            "a statement the cascade did not touch keeps its subject point"
        );
    }

    #[test]
    fn a_cascade_over_several_statements_names_and_retires_all_of_them() {
        let (_dir, mut db) = open_db();
        let forgotten = MemoryId::pack(0, 26, 1);
        let unrelated = MemoryId::pack(0, 27, 1);
        seed_memory(&mut db, forgotten);
        seed_memory(&mut db, unrelated);
        let pred = intern_pred(&mut db, "cascade-several");
        let doomed_subjects = [
            make_entity(&mut db, "cascade-three-a"),
            make_entity(&mut db, "cascade-three-b"),
            make_entity(&mut db, "cascade-three-c"),
        ];
        let doomed = [
            seed_statement(&mut db, pred, doomed_subjects[0], vec![(forgotten, 0.9)]),
            seed_statement(&mut db, pred, doomed_subjects[1], vec![(forgotten, 0.9)]),
            seed_statement(&mut db, pred, doomed_subjects[2], vec![(forgotten, 0.9)]),
        ];
        let survivor_subject_id = make_entity(&mut db, "cascade-three-survivor");
        let survivor = seed_statement(&mut db, pred, survivor_subject_id, vec![(unrelated, 0.9)]);

        let pool = question_pool();
        let vectors = [
            one_hot(4),
            one_hot(5),
            one_hot(6),
            one_hot(7),
            one_hot(8),
            one_hot(9),
            one_hot(10),
            one_hot(11),
        ];
        for (i, id) in doomed.iter().copied().enumerate() {
            seed_question_points(&pool, id, &vectors[i * 2], &vectors[i * 2 + 1]);
        }
        let survivor_object = one_hot(12);
        let survivor_subject = one_hot(13);
        seed_question_points(&pool, survivor, &survivor_object, &survivor_subject);

        let summary = drive_cascade(
            &mut db,
            ForgetCascadeJob {
                memory_id: forgotten,
                mode: ForgetCascadeMode::Hard,
                kind: ForgetCascadeKind::Apply,
                forgot_at_unix_nanos: NOW + 1,
            },
            DEFAULT_CASCADE_CONFIDENCE_THRESHOLD,
        );
        assert_eq!(summary.tombstoned_statement_ids.len(), 3);
        for id in doomed.iter() {
            assert!(summary.tombstoned_statement_ids.contains(id));
        }

        let retired = crate::workers::question_bridge::retire_question_points(
            &pool,
            &summary.tombstoned_statement_ids,
        );
        assert_eq!(retired, 3, "all three cascaded statements are retired");
        for (i, id) in doomed.iter().copied().enumerate() {
            assert!(!probeable(&pool, &vectors[i * 2]).contains(&id));
            assert!(!probeable(&pool, &vectors[i * 2 + 1]).contains(&id));
        }
        assert!(probeable(&pool, &survivor_object).contains(&survivor));
        assert!(probeable(&pool, &survivor_subject).contains(&survivor));
    }

    #[test]
    fn a_forgotten_memorys_mentions_are_archived() {
        let (_dir, mut db) = open_db();
        let m = MemoryId::pack(0, 31, 1);
        seed_memory(&mut db, m);
        let id = entity_named_by(&mut db, "archive-alice", m, NOW);
        assert_eq!(rendered(&db, id).as_deref(), Some("archive-alice"));

        drive_cascade(
            &mut db,
            soft_apply(m, NOW + 1),
            DEFAULT_CASCADE_CONFIDENCE_THRESHOLD,
        );

        let rows = mention_rows(&db, id);
        let citations = citation_rows(&db, id);
        assert_eq!(
            rows.len(),
            1,
            "the stable spelling remains while its citation is archived"
        );
        assert!(
            citations[0].is_archived(),
            "a forgotten memory's citation is archived"
        );
        assert_eq!(
            rendered(&db, id),
            None,
            "so the entity stops rendering a name derived from that memory"
        );
        assert_eq!(
            recoverable(&db, id).as_deref(),
            Some("archive-alice"),
            "and the name is still restorable, which is why the row is not collected"
        );
        assert!(row_exists(&db, id));
    }

    #[test]
    fn an_un_forget_inside_grace_restores_the_mention_exactly() {
        let (_dir, mut db) = open_db();
        let m = MemoryId::pack(0, 32, 1);
        seed_memory(&mut db, m);
        let id = entity_named_by(&mut db, "restore-alice", m, NOW);
        let before = citation_rows(&db, id);

        drive_cascade(
            &mut db,
            soft_apply(m, NOW + 1),
            DEFAULT_CASCADE_CONFIDENCE_THRESHOLD,
        );
        assert!(citation_rows(&db, id)[0].is_archived());

        drive_revert(&mut db, m, NOW + 2);

        assert_eq!(
            citation_rows(&db, id),
            before,
            "the un-forget restores the citation exactly: same key, sealed \
             attributes, instant, and flags"
        );
        assert_eq!(
            rendered(&db, id).as_deref(),
            Some("restore-alice"),
            "so a read renders the name the forget withdrew"
        );
    }

    #[test]
    fn a_row_with_no_readable_mention_becomes_collectable() {
        let (_dir, mut db) = open_db();
        let m = MemoryId::pack(0, 33, 1);
        seed_memory(&mut db, m);
        let id = entity_named_by(&mut db, "collect-alice", m, NOW);
        assert_eq!(resolves_by_name(&db, "collect-alice"), Some(id));

        drive_cascade(
            &mut db,
            soft_apply(m, NOW + 1),
            DEFAULT_CASCADE_CONFIDENCE_THRESHOLD,
        );
        let report = expire_grace(&mut db, m);

        assert_eq!(
            report.deleted_mentions, 1,
            "grace expiry range-deletes the archived mention"
        );
        assert_eq!(
            report.collected,
            vec![id],
            "a row with neither a readable mention nor a readable citation is collected"
        );
        assert!(mention_rows(&db, id).is_empty());
        assert!(!row_exists(&db, id), "its id stops resolving");
        assert_eq!(
            resolves_by_name(&db, "collect-alice"),
            None,
            "and the name tag dies with the row it sat on"
        );
    }

    #[test]
    fn an_entity_another_live_memory_mentions_keeps_its_name() {
        let (_dir, mut db) = open_db();
        let forgotten = MemoryId::pack(0, 34, 1);
        let surviving = MemoryId::pack(0, 35, 1);
        seed_memory(&mut db, forgotten);
        seed_memory(&mut db, surviving);
        // The forgotten memory named it first, so it is the mention a
        // read renders from until the forget archives it.
        let id = entity_named_by(&mut db, "first-spelling", forgotten, NOW);
        mention_from(&mut db, id, surviving, NOW + 1, "second-spelling");

        drive_cascade(
            &mut db,
            soft_apply(forgotten, NOW + 2),
            DEFAULT_CASCADE_CONFIDENCE_THRESHOLD,
        );

        let rows = mention_rows(&db, id);
        assert_eq!(rows.len(), 2);
        let citations = citation_rows(&db, id);
        let forgotten_row = citations
            .iter()
            .find(|r| r.memory_id() == forgotten)
            .expect("the forgotten memory's citation");
        let surviving_row = citations
            .iter()
            .find(|r| r.memory_id() == surviving)
            .expect("the surviving memory's citation");
        assert!(
            forgotten_row.is_archived(),
            "the forgotten memory's citation is archived"
        );
        assert!(
            !surviving_row.is_archived(),
            "another memory's citation is untouched"
        );
        assert_eq!(
            rendered(&db, id).as_deref(),
            Some("second-spelling"),
            "the entity keeps a name, rendered from the earliest mention that survives"
        );

        let report = expire_grace(&mut db, forgotten);
        assert!(
            report.collected.is_empty(),
            "a row another memory still names is not collected"
        );
        assert!(row_exists(&db, id));
    }

    #[test]
    fn forgetting_one_same_spelling_citation_preserves_the_other_session() {
        let (_dir, mut db) = open_db();
        let forgotten = MemoryId::pack(0, 37, 1);
        let surviving = MemoryId::pack(0, 38, 1);
        let surviving_session = SessionId::from(77);
        seed_memory(&mut db, forgotten);
        seed_memory(&mut db, surviving);
        let id = entity_named_by(&mut db, "shared-spelling", forgotten, NOW);
        mention_from_session(
            &mut db,
            id,
            surviving,
            NOW + 1,
            surviving_session,
            "shared-spelling",
        );
        assert_eq!(mention_rows(&db, id).len(), 1, "one stable spelling row");
        assert_eq!(
            citation_rows(&db, id).len(),
            2,
            "both memories are retained"
        );

        drive_cascade(
            &mut db,
            soft_apply(forgotten, NOW + 2),
            DEFAULT_CASCADE_CONFIDENCE_THRESHOLD,
        );
        let citations = citation_rows(&db, id);
        assert_eq!(citations.len(), 2);
        assert!(citations
            .iter()
            .find(|row| row.memory_id() == forgotten)
            .unwrap()
            .is_archived());
        assert!(!citations
            .iter()
            .find(|row| row.memory_id() == surviving)
            .unwrap()
            .is_archived());
        assert!(
            brain_metadata::entity::ops::entity_mentions_for_session(
                &db.read_txn().unwrap(),
                &fixture_keys(),
                __ts(),
                id,
                surviving_session,
            )
            .unwrap()
            .iter()
            .any(|view| view.has_live_citation()),
            "the sibling session still resolves this spelling"
        );
        assert!(
            brain_metadata::entity::ops::entity_mentions_for_session(
                &db.read_txn().unwrap(),
                &fixture_keys(),
                __ts(),
                id,
                SessionId::DEFAULT,
            )
            .unwrap()
            .is_empty(),
            "the forgotten session no longer resolves its archived citation"
        );
        assert_eq!(rendered(&db, id).as_deref(), Some("shared-spelling"));

        let expired = expire_grace(&mut db, forgotten);
        assert_eq!(expired.deleted_mentions, 1);
        let retried = expire_grace(&mut db, forgotten);
        assert_eq!(retried.deleted_mentions, 0, "expiry retry is idempotent");
        assert_eq!(
            mention_rows(&db, id).len(),
            1,
            "sibling citation keeps spelling"
        );
        assert_eq!(citation_rows(&db, id).len(), 1);
        assert_eq!(rendered(&db, id).as_deref(), Some("shared-spelling"));
    }

    #[test]
    fn a_merge_redirect_is_kept_when_nothing_names_it() {
        let (_dir, mut db) = open_db();
        let forgotten = MemoryId::pack(0, 36, 1);
        let surviving = MemoryId::pack(0, 37, 1);
        seed_memory(&mut db, forgotten);
        seed_memory(&mut db, surviving);
        let survivor = entity_named_by(&mut db, "merge-survivor", surviving, NOW);
        let merged = entity_named_by(&mut db, "merge-loser", forgotten, NOW + 1);
        {
            let wtxn = db.write_txn().unwrap();
            brain_metadata::entity::merge::merge_entity(
                &wtxn,
                survivor,
                merged,
                0.9,
                "duplicate".to_string(),
                brain_metadata::entity::merge::MergeActor::System,
                3600,
                NOW + 2,
            )
            .unwrap();
            wtxn.commit().unwrap();
        }

        drive_cascade(
            &mut db,
            soft_apply(forgotten, NOW + 3),
            DEFAULT_CASCADE_CONFIDENCE_THRESHOLD,
        );
        let report = expire_grace(&mut db, forgotten);

        // A merge leaves the merged entity's mentions where they are and
        // reroutes its statements and relations onto the survivor, so
        // the merged row ends up named by nothing and cited by nothing.
        // It is kept anyway: the merged id resolves through it and an
        // unmerge restores from it.
        assert!(
            report.kept_unnamed.contains(&merged),
            "a merge redirect is kept, unnamed"
        );
        assert!(
            !report.collected.contains(&merged),
            "and is never collected"
        );
        assert!(row_exists(&db, merged), "the merged id goes on resolving");
        assert!(row_exists(&db, survivor));
    }
}
