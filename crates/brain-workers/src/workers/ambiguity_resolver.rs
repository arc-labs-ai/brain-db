//! AmbiguityResolverWorker — periodic merge-review-queue sweeper.
//!
//! ## Why this exists
//!
//! The resolver's Tier 3b embedding probe sometimes scores a candidate
//! in the partial-match band (`[0.7, 0.78)`) — close enough to be
//! suspicious, not close enough to auto-alias. The resolver writes the
//! current surface form as a fresh entity AND enqueues a
//! `MergeReviewProposal` linking the new entity to the close candidate.
//!
//! This worker walks the queue on a slow cadence (default 1 h):
//!
//! - **Promote**: re-embed the new entity's canonical name and re-query
//!   the HNSW. If the recomputed cosine clears the auto-apply threshold
//!   (default 0.95), execute `merge_entity(candidate ← new)` and stamp
//!   the proposal `AutoApplied`.
//! - **Reject**: if the recomputed cosine has dropped below the
//!   partial-match floor (default 0.7), stamp the proposal `Rejected`.
//!   The entity diverged — the original suggestion is no longer
//!   plausible.
//! - **Expire**: any proposal that has sat `Pending` past
//!   `expire_after_secs` (default 30 days) is stamped `Expired`.
//! - **Wait**: if the new entity has no readable name — every subject who
//!   named it was erased — or its name is the empty string, there is nothing
//!   to re-embed, so nothing is checked and the proposal stays `Pending`. It
//!   is re-checked if a readable name appears, and expires by age otherwise.
//!   It is never `Rejected` for it: a rejection says the pair diverged, which
//!   no one measured.
//!
//! - **Accept by data**: a pending proposal of a tier the data decides
//!   (`proposal_tier::accepted_by_stated_facts`, the reference tier) is
//!   merged and stamped `AutoApplied` once the data states its pair alike
//!   (`brain_metadata::entity::review::stated_alike`); otherwise it stays
//!   `Pending` for an operator. It is never expired here. Each tick resumes
//!   the scan of such proposals where the last one stopped.
//!
//! Every merge here is automatic
//! (`brain_metadata::entity::merge::MergeAuthority::Automatic`): a pair review
//! judged distinct is never merged, and its proposal is stamped `Rejected`.
//!
//! ## Idempotency
//!
//! Re-running the worker on the same queue is safe:
//! - A row already promoted to `AutoApplied` is filtered out by the
//!   `(PENDING, _)` index scan.
//! - A promotion that crashed between `merge_entity` succeeding and the
//!   proposal status update would be re-attempted on the next tick;
//!   `merge_entity` rejects a double-merge (entity already
//!   `merged_into = Some(_)`), so the worker logs and falls through to
//!   stamping the status only.

use redb::ReadableTable;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::time::{Duration, Instant};

use std::collections::HashMap;

use brain_core::{EntityId, EntityTypeId, MergeId, NamespaceId};
use brain_index::entity_hnsw::EntityHnswIndex;
use brain_metadata::entity::merge::{merge_entity, EntityMergeOpError, MergeActor, MergeAuthority};
use brain_metadata::entity::review::{
    list_rechecked_proposals_by_status, list_stated_fact_proposals_after, stated_alike,
    update_proposal_recheck, update_proposal_status, ProposalKey,
};
use brain_metadata::tables::entity::{EntityMetadata, ENTITIES_TABLE};
use brain_metadata::tables::merge_review_queue::{proposal_status, MergeReviewProposal};
use brain_metadata::RowScope;
use brain_ops::AmbiguityResolverMetrics;
use brain_planner::executor::context::NamespaceStores;
use brain_planner::SharedMetadataDb;
use parking_lot::{Mutex, RwLock};

use crate::config::{WorkerConfig, WorkerKind};
use crate::context::WorkerContext;
use crate::error::WorkerError;
use crate::worker::Worker;

// ---------------------------------------------------------------------------
// Knobs.
// ---------------------------------------------------------------------------

pub use brain_core::worker_defaults::AMBIGUITY_RESOLVER_INTERVAL_SECS as DEFAULT_INTERVAL_SECS;

/// Hard cap on proposals visited per tick. 64 trades wide-fanout
/// against per-tick wall-clock (each visit costs one embed + one HNSW
/// query + a possible merge_entity).
pub const DEFAULT_MAX_PER_TICK: usize = 64;

/// Cosine the recomputed score must reach for the worker to promote a
/// proposal to an actual merge. 0.95 matches the "autonomous merge"
/// threshold.
pub const DEFAULT_AUTO_APPLY_THRESHOLD: f32 = 0.95;

/// Recomputed scores below this floor flip the proposal to `Rejected`
/// — the candidate is no longer a plausible match. Lower than the
/// resolver's tier-3b auto-alias threshold (0.78) but matches the
/// review-band floor.
pub const DEFAULT_REJECT_FLOOR: f32 = 0.7;

/// Days a proposal can sit `Pending` before the worker stamps
/// `Expired`. 30 days lets a meaningful number of HNSW ingest cycles
/// settle.
pub const DEFAULT_EXPIRE_AFTER_SECS: u64 = 30 * 24 * 60 * 60;

/// Top-K asked of the entity HNSW during one proposal re-check. Mirrors
/// `brain_extractors::resolver::EMBED_RESOLVE_TOP_K` (small constant —
/// the HNSW already returns scored candidates).
const RECHECK_TOP_K: usize = 8;

/// Per-cycle tuning. `WorkerConfig` covers cadence / batch / runtime;
/// this struct holds the proposal-specific knobs.
#[derive(Clone, Copy, Debug)]
pub struct AmbiguityResolverConfig {
    pub interval: Duration,
    pub max_per_tick: usize,
    pub auto_apply_threshold: f32,
    pub reject_floor: f32,
    pub expire_after_secs: u64,
    /// Grace window passed into `merge_entity` for auto-promoted
    /// merges. Operators can still unmerge through the wire path within
    /// this window. Defaults to 7 days (mirrors
    /// `entity::merge::DEFAULT_MERGE_GRACE_NANOS` / 1e9).
    pub merge_grace_seconds: u64,
}

impl Default for AmbiguityResolverConfig {
    fn default() -> Self {
        Self {
            interval: Duration::from_secs(DEFAULT_INTERVAL_SECS),
            max_per_tick: DEFAULT_MAX_PER_TICK,
            auto_apply_threshold: DEFAULT_AUTO_APPLY_THRESHOLD,
            reject_floor: DEFAULT_REJECT_FLOOR,
            expire_after_secs: DEFAULT_EXPIRE_AFTER_SECS,
            merge_grace_seconds: 7 * 24 * 60 * 60,
        }
    }
}

// ---------------------------------------------------------------------------
// Worker.
// ---------------------------------------------------------------------------

/// What one proposal re-check established.
#[derive(Debug)]
enum Recheck {
    /// The recomputed cosine between the proposal's pair.
    Score(f32),
    /// One of the pair is no longer an entity, so the proposal has nothing
    /// left to merge and is resolved rather than re-checked again.
    EndpointGone,
    /// Both entities exist, but the source has no surface to re-embed: it is
    /// unnamed, or named with the empty string. Nothing was measured, so the
    /// proposal is left `Pending` rather than given a verdict.
    NoSurface,
}

pub struct AmbiguityResolverWorker {
    config: WorkerConfig,
    knobs: AmbiguityResolverConfig,
    /// The namespace-store resolver. A merge-review proposal, the entity
    /// rows it names and the merge-log row a promotion writes all live in
    /// the owning namespace's own database under `ns/<id>/`, never in the
    /// shard-level store. A worker handed a single `Arc<MetadataDb>` was
    /// handed the shard store by its wiring and listed proposals from a
    /// table no proposal is ever written to.
    stores: NamespaceStores,
    entity_hnsw: Arc<RwLock<EntityHnswIndex>>,
    metrics: Option<Arc<AmbiguityResolverMetrics>>,
    /// Per namespace, the last proposal the data-acceptance scan read; the
    /// next tick resumes after it.
    stated_cursor: Mutex<HashMap<NamespaceId, ProposalKey>>,
}

impl AmbiguityResolverWorker {
    /// Build a worker with default knobs and the default sweep cadence.
    /// The metadata + HNSW handles are the same per-shard ones threaded
    /// through the extractor and statement-embed workers; the embedder a
    /// recheck runs on is resolved per entity from the owning namespace's
    /// registered credential.
    /// Override the cadence with [`Self::with_interval_secs`], which the
    /// shard wires from `[workers.ambiguity_resolver] interval_secs`.
    #[must_use]
    pub fn new(stores: NamespaceStores, entity_hnsw: Arc<RwLock<EntityHnswIndex>>) -> Self {
        let mut config = WorkerConfig::defaults_for(WorkerKind::AmbiguityResolver);
        config.interval = Duration::from_secs(DEFAULT_INTERVAL_SECS);
        Self {
            config,
            knobs: AmbiguityResolverConfig::default(),
            stores,
            entity_hnsw,
            metrics: None,
            stated_cursor: Mutex::new(HashMap::new()),
        }
    }

    /// Override the sweep cadence. The shard supplies
    /// `[workers.ambiguity_resolver] interval_secs`; a zero value is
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
    pub fn with_knobs(mut self, knobs: AmbiguityResolverConfig) -> Self {
        self.knobs = knobs;
        self
    }

    #[must_use]
    pub fn with_metrics(mut self, metrics: Arc<AmbiguityResolverMetrics>) -> Self {
        self.metrics = Some(metrics);
        self
    }

    /// One sweep tick. Public so integration tests can drive the worker
    /// without the scheduler.
    ///
    /// Returns the count of proposals processed (promoted + rejected +
    /// expired + still-pending-but-rechecked).
    pub async fn tick(&self, ctx: &WorkerContext) -> Result<usize, WorkerError> {
        let started = Instant::now();
        let now_ns = now_unix_nanos();
        if let Some(m) = &self.metrics {
            m.inc_sweeps();
        }
        let mut total = 0usize;
        let mut depth = 0usize;
        for (namespace, metadata) in self.stores.sweep_namespaces() {
            if ctx.is_shutdown() {
                break;
            }
            let (processed, pending_depth) = self.sweep_store(&metadata, ctx, now_ns).await?;
            let accepted = self.accept_stated_alike(namespace, &metadata, ctx, now_ns)?;
            total = total.saturating_add(processed).saturating_add(accepted);
            depth = depth.saturating_add(pending_depth);
        }
        if let Some(m) = &self.metrics {
            m.set_pending_queue_depth(depth as u64);
            m.observe_sweep_duration(started.elapsed().as_secs_f64());
        }
        Ok(total)
    }

    /// One tick's work against one namespace's store. Returns
    /// `(proposals processed, pending proposals the snapshot held)`.
    async fn sweep_store(
        &self,
        metadata: &SharedMetadataDb,
        ctx: &WorkerContext,
        now_ns: u64,
    ) -> Result<(usize, usize), WorkerError> {
        // ── 1. Snapshot up to `max_per_tick` Pending proposals. ─────
        let pending: Vec<MergeReviewProposal> = {
            let rtxn = metadata
                .read_txn()
                .map_err(|e| WorkerError::Internal(format!("read_txn: {e}")))?;
            list_rechecked_proposals_by_status(
                &rtxn,
                proposal_status::PENDING,
                self.knobs.max_per_tick,
            )
            .map_err(|e| WorkerError::Internal(format!("list_proposals: {e}")))?
        };
        let depth = pending.len();
        if pending.is_empty() {
            return Ok((0, 0));
        }

        // ── 2. Walk each proposal. ─────────────────────────────────
        let mut promoted = 0u64;
        let mut rejected = 0u64;
        let mut expired = 0u64;
        let mut still_pending = 0u64;

        for proposal in pending {
            if ctx.is_shutdown() {
                break;
            }
            let proposal_id = MergeId::from_bytes(proposal.proposal_id);

            // Expire-by-age short-circuit: if the proposal has been
            // sitting too long, terminal-stamp it without re-embedding.
            let age_secs = (now_ns.saturating_sub(proposal.proposed_at_unix_nanos)) / 1_000_000_000;
            if age_secs >= self.knobs.expire_after_secs {
                if let Err(e) = self.write_terminal(
                    metadata,
                    proposal.scope(),
                    proposal_id,
                    proposal_status::EXPIRED,
                    proposal.last_recheck_confidence,
                    now_ns,
                ) {
                    if let Some(m) = &self.metrics {
                        m.inc_errors();
                    }
                    tracing::warn!(
                        target: "brain_workers::ambiguity_resolver",
                        ?proposal_id,
                        error = %e,
                        "failed to mark proposal Expired",
                    );
                    continue;
                }
                expired += 1;
                continue;
            }

            // Re-check the proposal: embed the source entity's
            // canonical name, query the HNSW, find the cosine against
            // the candidate.
            let source = EntityId::from(proposal.source_entity);
            let candidate = EntityId::from(proposal.candidate_entity);
            let new_score = match self.recheck_score(metadata, ctx, source, candidate).await {
                Ok(Recheck::Score(s)) => s,
                Ok(Recheck::EndpointGone) => {
                    if let Err(e) = self.write_terminal(
                        metadata,
                        proposal.scope(),
                        proposal_id,
                        proposal_status::REJECTED,
                        proposal.last_recheck_confidence,
                        now_ns,
                    ) {
                        if let Some(m) = &self.metrics {
                            m.inc_errors();
                        }
                        tracing::warn!(target: "brain_workers::ambiguity_resolver", ?proposal_id, error = %e, "failed to reject proposal with missing endpoint");
                        continue;
                    }
                    rejected += 1;
                    continue;
                }
                Ok(Recheck::NoSurface) => {
                    // Not an error and not a verdict: the age rule above
                    // retires it if the name never becomes readable.
                    still_pending += 1;
                    continue;
                }
                Err(reason) => {
                    if let Some(m) = &self.metrics {
                        m.inc_errors();
                    }
                    tracing::warn!(
                        target: "brain_workers::ambiguity_resolver",
                        ?proposal_id,
                        reason,
                        "recheck failed; leaving proposal Pending",
                    );
                    continue;
                }
            };

            if new_score >= self.knobs.auto_apply_threshold {
                match self.promote(metadata, &proposal, new_score, now_ns) {
                    Ok(Promotion::Merged) => promoted += 1,
                    Ok(Promotion::Moot) => rejected += 1,
                    Err(e) => {
                        if let Some(m) = &self.metrics {
                            m.inc_errors();
                        }
                        tracing::warn!(
                            target: "brain_workers::ambiguity_resolver",
                            ?proposal_id,
                            error = %e,
                            "failed to promote proposal; leaving Pending",
                        );
                    }
                }
            } else if new_score < self.knobs.reject_floor {
                if let Err(e) = self.write_terminal(
                    metadata,
                    proposal.scope(),
                    proposal_id,
                    proposal_status::REJECTED,
                    new_score,
                    now_ns,
                ) {
                    if let Some(m) = &self.metrics {
                        m.inc_errors();
                    }
                    tracing::warn!(
                        target: "brain_workers::ambiguity_resolver",
                        ?proposal_id,
                        error = %e,
                        "failed to mark proposal Rejected",
                    );
                    continue;
                }
                rejected += 1;
            } else {
                // Still in the partial-match band — record the recheck
                // score for operator observability and move on.
                if let Err(e) =
                    self.write_recheck(metadata, proposal.scope(), proposal_id, new_score, now_ns)
                {
                    if let Some(m) = &self.metrics {
                        m.inc_errors();
                    }
                    tracing::warn!(
                        target: "brain_workers::ambiguity_resolver",
                        ?proposal_id,
                        error = %e,
                        "failed to update recheck score; leaving Pending",
                    );
                    continue;
                }
                still_pending += 1;
            }
        }

        if let Some(m) = &self.metrics {
            m.add_promoted(promoted);
            m.add_rejected(rejected);
            m.add_expired(expired);
        }

        Ok((
            (promoted + rejected + expired + still_pending) as usize,
            depth,
        ))
    }

    /// Merges each pending proposal of a tier the data decides whose pair
    /// the data states alike ([`stated_alike`]), reading at most
    /// `max_per_tick` proposals after the key the previous tick stopped at
    /// and starting over once the scan reaches the end. A proposal the data
    /// does not yet decide stays `Pending`. Returns how many were merged.
    fn accept_stated_alike(
        &self,
        namespace: NamespaceId,
        metadata: &SharedMetadataDb,
        ctx: &WorkerContext,
        now_ns: u64,
    ) -> Result<usize, WorkerError> {
        let after = self.stated_cursor.lock().get(&namespace).copied();
        let (proposals, verdicts) = {
            let rtxn = metadata
                .read_txn()
                .map_err(|e| WorkerError::Internal(format!("read_txn: {e}")))?;
            let proposals = list_stated_fact_proposals_after(
                &rtxn,
                proposal_status::PENDING,
                after,
                self.knobs.max_per_tick,
            )
            .map_err(|e| WorkerError::Internal(format!("list_proposals: {e}")))?;
            let verdicts: Vec<_> = proposals
                .iter()
                .map(|proposal| {
                    stated_alike(
                        &rtxn,
                        proposal.scope(),
                        EntityId::from(proposal.source_entity),
                        EntityId::from(proposal.candidate_entity),
                    )
                })
                .collect();
            (proposals, verdicts)
        };
        {
            let mut cursor = self.stated_cursor.lock();
            match proposals.last() {
                Some(last) if proposals.len() >= self.knobs.max_per_tick => {
                    cursor.insert(
                        namespace,
                        (last.namespace_id, last.space_id_bytes, last.proposal_id),
                    );
                }
                _ => {
                    cursor.remove(&namespace);
                }
            }
        }
        let mut promoted = 0usize;
        for (proposal, verdict) in proposals.iter().zip(verdicts) {
            if ctx.is_shutdown() {
                break;
            }
            let proposal_id = MergeId::from_bytes(proposal.proposal_id);
            let failed = match verdict {
                Ok(true) => match self.promote(metadata, proposal, proposal.confidence, now_ns) {
                    Ok(Promotion::Merged) => {
                        promoted += 1;
                        None
                    }
                    Ok(Promotion::Moot) => None,
                    Err(e) => Some(e.to_string()),
                },
                Ok(false) => None,
                Err(e) => Some(e.to_string()),
            };
            if let Some(error) = failed {
                if let Some(m) = &self.metrics {
                    m.inc_errors();
                }
                tracing::warn!(
                    target: "brain_workers::ambiguity_resolver",
                    ?proposal_id,
                    error,
                    "data acceptance failed; leaving proposal Pending",
                );
            }
        }
        if let Some(m) = &self.metrics {
            m.add_promoted(promoted as u64);
        }
        Ok(promoted)
    }

    /// Re-embed the source entity's canonical name and query the HNSW for the
    /// cosine against the candidate.
    ///
    /// Refuses to dereference a missing endpoint: a proposal whose source or
    /// candidate row is gone reports [`Recheck::EndpointGone`] without
    /// embedding anything. A source that exists but has no readable,
    /// non-empty name reports [`Recheck::NoSurface`]. A candidate that is still an entity but no longer
    /// among the source's nearest neighbours scores `0.0`, which rejects the
    /// proposal. `Err(reason)` is a transient embedder or HNSW failure, which
    /// leaves the proposal pending for a later tick.
    async fn recheck_score(
        &self,
        metadata: &SharedMetadataDb,
        ctx: &WorkerContext,
        source: EntityId,
        candidate: EntityId,
    ) -> Result<Recheck, String> {
        // Load the source's canonical name to embed, and the scope that owns
        // it: a recheck is billed to the namespace whose entity it re-embeds,
        // never to whichever tenant's proposal the sweep reached first.
        let (source_name, source_namespace, source_space) = {
            let db = metadata.as_ref();
            let rtxn = db.read_txn().map_err(|e| format!("read_txn: {e}"))?;
            let t = rtxn
                .open_table(ENTITIES_TABLE)
                .map_err(|e| format!("open_table: {e}"))?;
            let source_row: Option<EntityMetadata> = t
                .get(&source.to_bytes())
                .map_err(|e| format!("get source: {e}"))?
                .map(|g| g.value());
            let Some(r) = source_row else {
                return Ok(Recheck::EndpointGone);
            };
            if t.get(&candidate.to_bytes())
                .map_err(|e| format!("get candidate: {e}"))?
                .is_none()
            {
                return Ok(Recheck::EndpointGone);
            }
            let namespace = brain_metadata::namespace::namespace_name(
                &rtxn,
                brain_core::NamespaceId::from(r.namespace_id),
            )
            .ok()
            .flatten()
            .unwrap_or_else(|| brain_extractors::SYSTEM_NAMESPACE.to_string());
            // The row carries no name: the source entity's name is what its
            // earliest surviving mention spells, which is also what the
            // recheck must embed. An entity with no readable mention has no
            // surface to re-probe with, so the pair is left alone — pending,
            // not rejected.
            let keys = db
                .entity_keys(r.scope())
                .map_err(|e| format!("entity keys: {e}"))?;
            let rendered = brain_metadata::entity::ops::entity_rendered_name(&rtxn, &*keys, source)
                .map_err(|e| format!("source name: {e}"))?;
            // Unnamed: `None` is the absence, decided by the render.
            let Some(name) = rendered else {
                return Ok(Recheck::NoSurface);
            };
            // Named, but with the empty string: a real name, and still no
            // surface an embedding can be taken of.
            let surface = name.canonical_name;
            if surface.is_empty() {
                return Ok(Recheck::NoSurface);
            }
            (surface, namespace, r.space_id_bytes)
        };
        let embedder = brain_ops::handlers::embed_credential::embedder_for(
            &ctx.ops,
            &source_namespace,
            source_space,
            brain_ops::handlers::embed_credential::EmbedUse::Read,
        )
        .await
        .map_err(|e| format!("embedder failed: {e}"))?;
        let vector = brain_ops::embedding::embed_reactor_safe(&embedder, &source_name)
            .await
            .map_err(|e| format!("embedder failed: {e}"))?;
        let hits = {
            let hnsw = self.entity_hnsw.read();
            if hnsw.is_empty() {
                return Ok(Recheck::Score(0.0));
            }
            hnsw.search(&vector, RECHECK_TOP_K)
                .map_err(|e| format!("hnsw search: {e}"))?
        };
        // Find the candidate's cosine. If it isn't in the top-K, the
        // candidate is no longer competitive — treat as 0.0 so the
        // worker rejects the proposal.
        for (eid, score) in hits {
            if eid == candidate {
                return Ok(Recheck::Score(score));
            }
        }
        Ok(Recheck::Score(0.0))
    }

    /// Execute `merge_entity` for the proposal and stamp the row
    /// `AutoApplied`. Both happen inside one wtxn so the merge audit
    /// row and the proposal terminal-stamp commit together.
    ///
    /// The scope, the id and the pair are the proposal's own: what is merged
    /// and what is stamped are read off one row, so they cannot disagree.
    ///
    /// The merge is [`MergeAuthority::Automatic`]: a pair review judged
    /// distinct is not merged, and the proposal is stamped `Rejected`
    /// ([`Promotion::Moot`]) so no later tick takes it up again.
    fn promote(
        &self,
        metadata: &SharedMetadataDb,
        proposal: &MergeReviewProposal,
        recheck_score: f32,
        now_ns: u64,
    ) -> Result<Promotion, WorkerError> {
        let scope = proposal.scope();
        let proposal_id = MergeId::from_bytes(proposal.proposal_id);
        let source = EntityId::from(proposal.source_entity);
        let candidate = EntityId::from(proposal.candidate_entity);
        let wtxn = metadata
            .statement_write_txn()
            .map_err(|e| WorkerError::Internal(format!("write_txn: {e}")))?;
        match merge_entity(
            &wtxn,
            candidate,
            source,
            recheck_score,
            "merge_review_queue: auto-promoted by ambiguity-resolver worker".to_string(),
            MergeActor::System,
            MergeAuthority::Automatic,
            self.knobs.merge_grace_seconds,
            now_ns,
        ) {
            Ok(_audit_id) => {}
            Err(
                EntityMergeOpError::AlreadyMerged(_, _) | EntityMergeOpError::JudgedDistinct { .. },
            ) => {
                // A concurrent write merged one side already, or review
                // judged the pair distinct and an automatic merge never
                // overrides that: the proposal is moot. Stamp it Rejected so
                // the operator audit shows the resolution and no later tick
                // takes it up again.
                update_proposal_status(
                    &wtxn,
                    scope,
                    proposal_id,
                    proposal_status::REJECTED,
                    recheck_score,
                    now_ns,
                )
                .map_err(|e| WorkerError::Internal(format!("update_proposal_status: {e}")))?;
                wtxn.commit()
                    .map_err(|e| WorkerError::Internal(format!("commit: {e}")))?;
                return Ok(Promotion::Moot);
            }
            Err(e) => {
                return Err(WorkerError::Ops(format!("merge_entity: {e}")));
            }
        }
        update_proposal_status(
            &wtxn,
            scope,
            proposal_id,
            proposal_status::AUTO_APPLIED,
            recheck_score,
            now_ns,
        )
        .map_err(|e| WorkerError::Internal(format!("update_proposal_status: {e}")))?;
        wtxn.commit()
            .map_err(|e| WorkerError::Internal(format!("commit: {e}")))?;
        Ok(Promotion::Merged)
    }

    /// Stamp a proposal terminal (Rejected or Expired).
    fn write_terminal(
        &self,
        metadata: &SharedMetadataDb,
        scope: RowScope,
        proposal_id: MergeId,
        new_status: u8,
        recheck_score: f32,
        now_ns: u64,
    ) -> Result<(), WorkerError> {
        let wtxn = metadata
            .write_txn()
            .map_err(|e| WorkerError::Internal(format!("write_txn: {e}")))?;
        update_proposal_status(&wtxn, scope, proposal_id, new_status, recheck_score, now_ns)
            .map_err(|e| WorkerError::Internal(format!("update_proposal_status: {e}")))?;
        wtxn.commit()
            .map_err(|e| WorkerError::Internal(format!("commit: {e}")))?;
        Ok(())
    }

    /// Record a recheck score without changing the status.
    fn write_recheck(
        &self,
        metadata: &SharedMetadataDb,
        scope: RowScope,
        proposal_id: MergeId,
        recheck_score: f32,
        now_ns: u64,
    ) -> Result<(), WorkerError> {
        let wtxn = metadata
            .write_txn()
            .map_err(|e| WorkerError::Internal(format!("write_txn: {e}")))?;
        update_proposal_recheck(&wtxn, scope, proposal_id, recheck_score, now_ns)
            .map_err(|e| WorkerError::Internal(format!("update_proposal_recheck: {e}")))?;
        wtxn.commit()
            .map_err(|e| WorkerError::Internal(format!("commit: {e}")))?;
        Ok(())
    }
}

impl Worker for AmbiguityResolverWorker {
    fn name(&self) -> &'static str {
        WorkerKind::AmbiguityResolver.name()
    }

    fn kind(&self) -> WorkerKind {
        WorkerKind::AmbiguityResolver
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

// `EntityTypeId` is only used for compile-time documentation that the
// recheck path operates over a single shard's entity HNSW (mixed-type
// indexing is acceptable because the HNSW is per-shard). Suppress the
// unused import in release builds via this dummy reference.
/// What promoting one proposal did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Promotion {
    /// The pair was merged and the proposal stamped `AutoApplied`.
    Merged,
    /// The pair could not be merged automatically, one side already merged
    /// or the pair judged distinct by review; the proposal was stamped
    /// `Rejected`.
    Moot,
}

fn _ensure_entity_type_referenced() -> EntityTypeId {
    EntityTypeId(0)
}

fn now_unix_nanos() -> u64 {
    use std::time::{SystemTime, UNIX_EPOCH};
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0)
}

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

#[cfg(all(test, not(miri)))]
mod tests {
    use redb::ReadableTable;
    use std::rc::Rc;
    fn __ts() -> brain_metadata::RowScope {
        brain_metadata::RowScope::from_bytes(brain_core::NamespaceId::SYSTEM.raw(), [0xA1; 16])
    }

    use super::*;
    use brain_core::{Entity, EntityType};
    use brain_embed::Dispatcher;
    use brain_embed::VECTOR_DIM;
    use brain_index::entity_hnsw::EntityHnswParams;

    use brain_metadata::entity::ops::normalize_name;
    use brain_metadata::entity::review::{enqueue_merge_proposal, proposal_get};
    use brain_metadata::tables::merge_review_queue::proposal_tier;
    use brain_metadata::MetadataDb;

    use std::collections::HashMap;
    use std::sync::atomic::AtomicBool;
    use std::sync::Mutex as StdMutex;

    fn glommio_run<F, Fut, T>(f: F) -> T
    where
        F: FnOnce() -> Fut + Send + 'static,
        Fut: std::future::Future<Output = T> + 'static,
        T: Send + 'static,
    {
        glommio::LocalExecutorBuilder::default()
            .name("ambiguity-test")
            .spawn(move || async move { f().await })
            .expect("spawn glommio test executor")
            .join()
            .expect("test executor join")
    }

    const NOW: u64 = 1_700_000_000_000_000_000;

    /// Real "now" in unix nanos — tests that enqueue Pending proposals
    /// use this so the worker's wall-clock age check doesn't trip the
    /// expiry branch. The `NOW` constant above is the fixture-clock
    /// timestamp threaded into `EntityType::new_active`; the worker
    /// uses `SystemTime::now()` internally, so proposed_at_unix_nanos
    /// needs to track real time.
    fn real_now_unix_nanos() -> u64 {
        use std::time::{SystemTime, UNIX_EPOCH};
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0)
    }

    /// Deterministic embedder driven by a `name → vector` table. Misses
    /// fall back to a vector orthogonal to every fixture.
    struct ScriptedEmbedder {
        table: StdMutex<HashMap<String, [f32; VECTOR_DIM]>>,
    }

    impl ScriptedEmbedder {
        fn new() -> Self {
            Self {
                table: StdMutex::new(HashMap::new()),
            }
        }

        fn set(&self, key: &str, v: [f32; VECTOR_DIM]) {
            self.table.lock().unwrap().insert(key.to_string(), v);
        }
    }

    impl Dispatcher for ScriptedEmbedder {
        fn embed<'a>(&'a self, text: &'a str) -> brain_embed::EmbedFuture<'a> {
            Box::pin(async move {
                if let Some(v) = self.table.lock().unwrap().get(text).copied() {
                    return Ok(v);
                }
                let h = blake3::hash(text.as_bytes());
                let axis = (u32::from_le_bytes([
                    h.as_bytes()[0],
                    h.as_bytes()[1],
                    h.as_bytes()[2],
                    h.as_bytes()[3],
                ]) as usize
                    % (VECTOR_DIM - 32))
                    + 32;
                let mut v = [0.0_f32; VECTOR_DIM];
                v[axis] = 1.0;
                Ok(v)
            })
        }

        fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
            Box::pin(async move {
                let mut out = Vec::with_capacity(texts.len());
                for t in texts {
                    out.push(self.embed(t).await?);
                }
                Ok(out)
            })
        }

        fn query_prefix(&self) -> &str {
            ""
        }
        fn fingerprint(&self) -> [u8; 16] {
            [0xAB; 16]
        }
    }

    fn shared_axis(peak: usize, co: usize, peak_w: f32, co_w: f32) -> [f32; VECTOR_DIM] {
        let mut v = [0.0_f32; VECTOR_DIM];
        v[peak] = peak_w;
        v[co] = co_w;
        let norm = (peak_w * peak_w + co_w * co_w).sqrt();
        if norm > 0.0 {
            v[peak] /= norm;
            v[co] /= norm;
        }
        v
    }

    struct Fixture {
        _dir: tempfile::TempDir,
        /// The store the worker's sweep reaches. Every seed lands here.
        metadata: Arc<MetadataDb>,
        /// The resolver the worker is constructed over — the same one the
        /// context carries, so the worker's sweep reaches `metadata`.
        stores: NamespaceStores,
        hnsw: Arc<RwLock<EntityHnswIndex>>,
        embedder: Arc<ScriptedEmbedder>,
        worker_ctx: WorkerContext,
    }

    /// The worker context, plus the store the worker's sweep actually
    /// reaches. The returned store is the caller namespace's own, keyed on
    /// the chain from construction, and is where every seed must land.
    fn build_worker_ctx(
        shard_root: &std::path::Path,
        embedder: Arc<dyn Dispatcher>,
    ) -> (WorkerContext, Arc<MetadataDb>) {
        let fx = crate::test_support::shard_fixture(shard_root, embedder);
        let metadata = fx.tenant.clone();
        let ops =
            Rc::new(brain_ops::test_support::ops_context_for_tests_owning_tempdir(fx.executor));
        (
            WorkerContext {
                ops,
                shutdown: Arc::new(AtomicBool::new(false)),
            },
            metadata,
        )
    }

    /// A worker context whose only job is to carry an embedder.
    ///
    /// The worker under test holds its own store handle, so nothing reads
    /// this context's store — but it must still be a store of its own: redb
    /// refuses a second open of a file another resolver already holds. The
    /// shard root is leaked for the same reason
    /// `ops_context_for_tests_owning_tempdir` leaks its tantivy directory.
    fn ctx_carrying_embedder(embedder: Arc<dyn Dispatcher>) -> WorkerContext {
        let dir = tempfile::tempdir().unwrap();
        let (ctx, _tenant) = build_worker_ctx(dir.path(), embedder);
        std::mem::forget(dir);
        ctx
    }

    fn fixture() -> Fixture {
        let dir = tempfile::tempdir().unwrap();
        let hnsw = Arc::new(RwLock::new(
            EntityHnswIndex::new(EntityHnswParams::default()).unwrap(),
        ));
        let embedder = Arc::new(ScriptedEmbedder::new());
        // The store is keyed with the same fixture material every seed
        // here passes explicitly, so a tag computed by a seed and a tag
        // computed by the worker agree. Keyless, `recheck_score` refuses
        // at the key boundary before it ever embeds.
        let (worker_ctx, metadata) =
            build_worker_ctx(dir.path(), embedder.clone() as Arc<dyn Dispatcher>);
        let stores = worker_ctx.ops.executor.stores.clone();
        Fixture {
            _dir: dir,
            metadata,
            stores,
            hnsw,
            embedder,
            worker_ctx,
        }
    }

    /// Seed one entity row in redb + insert into the entity HNSW with
    /// the chosen vector.
    fn seed_entity(
        d: &Arc<MetadataDb>,
        hnsw: &Arc<RwLock<EntityHnswIndex>>,
        canonical: &str,
        vector: [f32; VECTOR_DIM],
    ) -> EntityId {
        let id = EntityId::new();
        let ent = Entity::new_active(
            id,
            EntityType::PERSON_ID,
            canonical.into(),
            normalize_name(canonical),
            NOW,
        );
        let wtxn = d.write_txn().unwrap();
        brain_metadata::entity::ops::entity_put_named(
            &wtxn,
            &brain_metadata::tables::entity_mention::fixture_entity_keys(),
            __ts(),
            &ent,
            Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT),
            brain_core::SessionId::NONE,
            brain_core::MemoryId::from_raw(1),
            1,
        )
        .unwrap();
        wtxn.commit().unwrap();
        hnsw.write().insert(id, &vector).unwrap();
        id
    }

    fn enqueue(
        d: &Arc<MetadataDb>,
        source: EntityId,
        candidate: EntityId,
        confidence: f32,
        proposed_at_unix_nanos: u64,
    ) -> MergeId {
        let pid = MergeId::new();
        let wtxn = d.write_txn().unwrap();
        enqueue_merge_proposal(
            &wtxn,
            __ts(),
            pid,
            source,
            candidate,
            confidence,
            proposal_tier::EMBEDDING,
            proposed_at_unix_nanos,
        )
        .unwrap();
        wtxn.commit().unwrap();
        pid
    }

    #[test]
    fn tick_promotes_proposal_when_confidence_grows() {
        glommio_run(|| async {
            // Seed Acme + Acme Holdings far apart (proposal cosine ~0.75),
            // then after the proposal is filed move Acme Holdings' HNSW
            // vector very close to Acme's so the recompute clears 0.95.
            let fx = fixture();
            let acme_v = shared_axis(10, 11, 1.0, 0.0);
            let acme = seed_entity(&fx.metadata, &fx.hnsw, "Acme", acme_v);
            let original_holdings_v = shared_axis(10, 11, 0.75, 0.661);
            let holdings =
                seed_entity(&fx.metadata, &fx.hnsw, "Acme Holdings", original_holdings_v);

            // Proposal: holdings → acme, original cosine 0.75. Use real
            // wall-clock now so the worker's age check doesn't trip
            // expiry.
            let pid = enqueue(&fx.metadata, holdings, acme, 0.75, real_now_unix_nanos());

            // Simulate "context grew": the worker re-embeds "Acme Holdings"
            // and finds it almost identical to Acme. Replace the embedder's
            // mapping for "Acme Holdings" with a near-clone of acme_v, and
            // re-insert that same vector into the HNSW for the holdings id.
            // The HNSW already has the original vector at this id; insert
            // returns an error on duplicate, so the simplest way to flip
            // the cosine is to rebuild the holdings HNSW row by deleting it
            // and re-inserting. HNSW lacks a delete API in this codebase,
            // so we instead make the embedder return the new "close"
            // vector AND we seed a NEW entity to act as the promoted
            // candidate. The neat alternative: keep holdings unchanged in
            // the HNSW (so the search returns it at the original cosine)
            // and use the "embedder returns a vector that now puts
            // holdings at 0.97 from acme" path — embedder controls the
            // query vector, not the stored vector.
            //
            // Pre-recheck embedder mapping wasn't set, so the worker would
            // fall back to its hash fallback. Set "Acme Holdings" to a
            // vector that, when used as the query vector, scores high
            // against acme_v in the HNSW. Since cosine(query, acme_v) =
            // dot(query, acme_v) for unit vectors and acme_v = (1, 0) on
            // (10, 11), we set query = (0.98, 0.199) → cosine ≈ 0.98.
            let close_v = shared_axis(10, 11, 0.98, 0.199);
            fx.embedder.set("Acme Holdings", close_v);

            // But the worker reads the *candidate* (acme) score in the HNSW
            // result list. The HNSW's neighbour set when queried with
            // close_v sees acme_v at cosine 0.98 and original_holdings_v
            // at cosine cosine(close_v, original_holdings_v) ≈ ...
            // The worker walks `hits` looking for `candidate == acme`, so
            // we need acme to be returned with cosine ≥ auto_apply.
            // close_v ⋅ acme_v = 0.98 ≥ 0.95.

            let metrics = Arc::new(AmbiguityResolverMetrics::new());
            let worker = AmbiguityResolverWorker::new(fx.stores.clone(), fx.hnsw.clone())
                .with_metrics(metrics.clone());

            let processed = worker.tick(&fx.worker_ctx).await.unwrap();
            assert_eq!(processed, 1, "exactly one proposal processed");

            let rtxn = fx.metadata.as_ref().read_txn().unwrap();
            let updated = proposal_get(&rtxn, __ts(), pid).unwrap().unwrap();
            assert_eq!(
                updated.status,
                proposal_status::AUTO_APPLIED,
                "proposal must be AutoApplied; got {} with recheck {}",
                updated.status,
                updated.last_recheck_confidence,
            );
            assert!(
                updated.last_recheck_confidence >= DEFAULT_AUTO_APPLY_THRESHOLD,
                "recheck must clear the auto-apply threshold; got {}",
                updated.last_recheck_confidence,
            );

            // The candidate must now be the holdings' `merged_into`.
            let t = rtxn
                .open_table(brain_metadata::tables::entity::ENTITIES_TABLE)
                .unwrap();
            let holdings_row = t.get(&holdings.to_bytes()).unwrap().unwrap().value();
            assert_eq!(
                holdings_row.merged_into_bytes,
                Some(acme.to_bytes()),
                "holdings must now redirect to acme",
            );

            let m = metrics.snapshot();
            assert_eq!(m.proposals_promoted_to_merge_total, 1);
            assert_eq!(m.sweeps_total, 1);
        });
    }

    #[test]
    fn tick_rejects_when_confidence_drops() {
        glommio_run(|| async {
            let fx = fixture();
            let acme_v = shared_axis(20, 21, 1.0, 0.0);
            let acme = seed_entity(&fx.metadata, &fx.hnsw, "Acme", acme_v);
            let bitcoin_v = shared_axis(80, 81, 1.0, 0.0);
            let bitcoin = seed_entity(&fx.metadata, &fx.hnsw, "Bitcoin", bitcoin_v);

            let pid = enqueue(&fx.metadata, bitcoin, acme, 0.75, real_now_unix_nanos());

            // Recheck: embedder returns a vector orthogonal to acme_v so
            // the cosine drops to ~0.
            let orthogonal = shared_axis(80, 81, 1.0, 0.0);
            fx.embedder.set("Bitcoin", orthogonal);

            let metrics = Arc::new(AmbiguityResolverMetrics::new());
            let worker = AmbiguityResolverWorker::new(fx.stores.clone(), fx.hnsw.clone())
                .with_metrics(metrics.clone());

            worker.tick(&fx.worker_ctx).await.unwrap();
            let rtxn = fx.metadata.as_ref().read_txn().unwrap();
            let updated = proposal_get(&rtxn, __ts(), pid).unwrap().unwrap();
            assert_eq!(updated.status, proposal_status::REJECTED);
            let m = metrics.snapshot();
            assert_eq!(m.proposals_rejected_total, 1);
        });
    }

    #[test]
    fn recheck_embed_allows_sibling_progress() {
        glommio_run(|| async {
            struct SlowDispatcher {
                started: Arc<AtomicBool>,
                finished: Arc<AtomicBool>,
            }

            impl Dispatcher for SlowDispatcher {
                fn embed<'a>(&'a self, _text: &'a str) -> brain_embed::EmbedFuture<'a> {
                    Box::pin(async move {
                        self.started
                            .store(true, std::sync::atomic::Ordering::SeqCst);
                        std::thread::sleep(std::time::Duration::from_millis(100));
                        self.finished
                            .store(true, std::sync::atomic::Ordering::SeqCst);
                        Ok({
                            let mut v = [0.0; VECTOR_DIM];
                            v[0] = 1.0;
                            v
                        })
                    })
                }

                fn embed_batch<'a>(
                    &'a self,
                    texts: &'a [&'a str],
                ) -> brain_embed::EmbedBatchFuture<'a> {
                    Box::pin(async move {
                        let mut out = Vec::with_capacity(texts.len());
                        for t in texts {
                            out.push(self.embed(t).await?);
                        }
                        Ok(out)
                    })
                }

                fn query_prefix(&self) -> &str {
                    ""
                }
                fn fingerprint(&self) -> [u8; 16] {
                    [0xAE; 16]
                }
            }

            let fx = fixture();
            let source = seed_entity(
                &fx.metadata,
                &fx.hnsw,
                "Source",
                shared_axis(0, 1, 1.0, 0.0),
            );
            let candidate = seed_entity(
                &fx.metadata,
                &fx.hnsw,
                "Candidate",
                shared_axis(0, 1, 1.0, 0.0),
            );
            let started = Arc::new(AtomicBool::new(false));
            let finished = Arc::new(AtomicBool::new(false));
            let embedder: Arc<dyn Dispatcher> = Arc::new(SlowDispatcher {
                started: started.clone(),
                finished: finished.clone(),
            });
            // The recheck resolves its embedder from the operation context, so
            // the slow pass has to be the one that context carries.
            let ctx = ctx_carrying_embedder(embedder);
            let worker = AmbiguityResolverWorker::new(fx.stores.clone(), fx.hnsw.clone());
            let recheck = worker.recheck_score(&fx.metadata, &ctx, source, candidate);
            // Bounded: a recheck that refuses before it embeds never sets
            // `started`, and an unbounded probe then waits for an event
            // that cannot arrive — which hangs the whole suite instead of
            // failing one test.
            let probe = async {
                let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
                while !started.load(std::sync::atomic::Ordering::SeqCst) {
                    if std::time::Instant::now() >= deadline {
                        return None;
                    }
                    glommio::timer::sleep(std::time::Duration::from_millis(1)).await;
                }
                Some(!finished.load(std::sync::atomic::Ordering::SeqCst))
            };
            let (score, progressed) = futures_lite::future::zip(recheck, probe).await;
            assert!(score.is_ok(), "recheck failed: {score:?}");
            assert_eq!(
                progressed,
                Some(true),
                "the embed must be in flight while a sibling task runs; `None` means it never \
                 started, so the recheck refused before reaching the embedder",
            );
        });
    }

    /// Counts the embeds it served, so a test can tell which key paid.
    struct CountingEmbedder {
        calls: Arc<std::sync::atomic::AtomicUsize>,
    }

    impl Dispatcher for CountingEmbedder {
        fn embed<'a>(&'a self, _text: &'a str) -> brain_embed::EmbedFuture<'a> {
            Box::pin(async move {
                self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                let mut v = [0.0; VECTOR_DIM];
                v[0] = 1.0;
                Ok(v)
            })
        }

        fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
            Box::pin(async move {
                let mut out = Vec::with_capacity(texts.len());
                for t in texts {
                    out.push(self.embed(t).await?);
                }
                Ok(out)
            })
        }

        fn query_prefix(&self) -> &str {
            ""
        }
        fn fingerprint(&self) -> [u8; 16] {
            [0xB1; 16]
        }
    }

    /// Serves one tagged embedder to exactly one namespace, and records every
    /// scope it was asked about.
    struct TenantEmbedderDouble {
        serves: String,
        embedder: Arc<dyn Dispatcher>,
        asked: StdMutex<Vec<(String, [u8; 16])>>,
    }

    impl std::fmt::Debug for TenantEmbedderDouble {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("TenantEmbedderDouble")
                .finish_non_exhaustive()
        }
    }

    impl brain_ops::embed_credential::TenantEmbedderResolver for TenantEmbedderDouble {
        fn embedder_for(
            &self,
            namespace: &str,
            space: [u8; 16],
        ) -> Result<
            Option<Arc<dyn Dispatcher>>,
            brain_ops::embed_credential::TenantEmbedderResolutionError,
        > {
            self.asked
                .lock()
                .expect("asked log")
                .push((namespace.to_string(), space));
            Ok((namespace == self.serves).then(|| self.embedder.clone()))
        }
    }

    /// A worker context whose operator embedder is `operator` and whose
    /// tenant resolver serves only `serves`.
    fn ctx_with_tenant_embedder(
        operator: Arc<dyn Dispatcher>,
        resolver: Arc<TenantEmbedderDouble>,
    ) -> WorkerContext {
        let base = ctx_carrying_embedder(operator);
        let ops = Rc::new(
            (*base.ops)
                .clone()
                .with_tenant_embedder_resolver(Some(resolver)),
        );
        WorkerContext {
            ops,
            shutdown: Arc::new(AtomicBool::new(false)),
        }
    }

    #[test]
    fn a_recheck_embeds_on_the_credential_the_entitys_namespace_registered() {
        let (tenant, operator, asked) = glommio_run(|| async {
            let fx = fixture();
            let source = seed_entity(
                &fx.metadata,
                &fx.hnsw,
                "Source",
                shared_axis(0, 1, 1.0, 0.0),
            );
            let candidate = seed_entity(
                &fx.metadata,
                &fx.hnsw,
                "Candidate",
                shared_axis(0, 1, 1.0, 0.0),
            );
            let operator_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let tenant_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let resolver = Arc::new(TenantEmbedderDouble {
                serves: brain_extractors::SYSTEM_NAMESPACE.to_string(),
                embedder: Arc::new(CountingEmbedder {
                    calls: tenant_calls.clone(),
                }),
                asked: StdMutex::new(Vec::new()),
            });
            let ctx = ctx_with_tenant_embedder(
                Arc::new(CountingEmbedder {
                    calls: operator_calls.clone(),
                }),
                resolver.clone(),
            );
            let worker = AmbiguityResolverWorker::new(fx.stores.clone(), fx.hnsw.clone());

            worker
                .recheck_score(&fx.metadata, &ctx, source, candidate)
                .await
                .expect("recheck must run");

            let asked = resolver.asked.lock().expect("asked log").clone();
            (
                tenant_calls.load(std::sync::atomic::Ordering::SeqCst),
                operator_calls.load(std::sync::atomic::Ordering::SeqCst),
                asked,
            )
        });

        assert_eq!(tenant, 1, "the recheck must embed on the tenant's own key");
        assert_eq!(
            operator, 0,
            "the operator must not pay for a tenant that brought a key"
        );
        assert_eq!(
            asked.as_slice(),
            &[(
                brain_extractors::SYSTEM_NAMESPACE.to_string(),
                __ts().space_id_bytes
            )],
            "the scope asked about must be the one on the entity's own row"
        );
    }

    #[test]
    fn a_recheck_for_a_namespace_with_no_credential_embeds_on_the_operators_key() {
        let (tenant, operator) = glommio_run(|| async {
            let fx = fixture();
            let source = seed_entity(
                &fx.metadata,
                &fx.hnsw,
                "Source",
                shared_axis(0, 1, 1.0, 0.0),
            );
            let candidate = seed_entity(
                &fx.metadata,
                &fx.hnsw,
                "Candidate",
                shared_axis(0, 1, 1.0, 0.0),
            );
            let operator_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let tenant_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let resolver = Arc::new(TenantEmbedderDouble {
                serves: "globex".to_string(),
                embedder: Arc::new(CountingEmbedder {
                    calls: tenant_calls.clone(),
                }),
                asked: StdMutex::new(Vec::new()),
            });
            let ctx = ctx_with_tenant_embedder(
                Arc::new(CountingEmbedder {
                    calls: operator_calls.clone(),
                }),
                resolver,
            );
            let worker = AmbiguityResolverWorker::new(fx.stores.clone(), fx.hnsw.clone());

            worker
                .recheck_score(&fx.metadata, &ctx, source, candidate)
                .await
                .expect("a namespace with no credential must still get its recheck");

            (
                tenant_calls.load(std::sync::atomic::Ordering::SeqCst),
                operator_calls.load(std::sync::atomic::Ordering::SeqCst),
            )
        });

        assert_eq!(
            operator, 1,
            "derivation for a credential-free namespace embeds on the operator's key"
        );
        assert_eq!(tenant, 0);
    }

    #[test]
    fn tick_expires_old_proposals() {
        let fx = fixture();
        let acme = seed_entity(
            &fx.metadata,
            &fx.hnsw,
            "Acme",
            shared_axis(30, 31, 1.0, 0.0),
        );
        let holdings = seed_entity(
            &fx.metadata,
            &fx.hnsw,
            "Holdings",
            shared_axis(30, 31, 0.75, 0.661),
        );
        // Proposed_at_unix_nanos = real_now - 31 days so the worker's
        // wall-clock age check trips the 30-day expiry threshold.
        let thirty_one_days_ago =
            real_now_unix_nanos().saturating_sub(31 * 24 * 60 * 60 * 1_000_000_000);
        let pid = enqueue(&fx.metadata, holdings, acme, 0.75, thirty_one_days_ago);
        let metrics = Arc::new(AmbiguityResolverMetrics::new());
        let worker = AmbiguityResolverWorker::new(fx.stores.clone(), fx.hnsw.clone())
            .with_metrics(metrics.clone());

        futures_lite::future::block_on(worker.tick(&fx.worker_ctx)).unwrap();
        let rtxn = fx.metadata.as_ref().read_txn().unwrap();
        let updated = proposal_get(&rtxn, __ts(), pid).unwrap().unwrap();
        assert_eq!(updated.status, proposal_status::EXPIRED);
        let m = metrics.snapshot();
        assert_eq!(m.proposals_expired_total, 1);
    }

    #[test]
    fn empty_queue_is_a_no_op() {
        let fx = fixture();
        let worker = AmbiguityResolverWorker::new(fx.stores.clone(), fx.hnsw.clone());
        let processed = futures_lite::future::block_on(worker.tick(&fx.worker_ctx)).unwrap();
        assert_eq!(processed, 0);
    }
}
