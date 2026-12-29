//! Merge-review-queue CRUD helpers — free functions over
//! `WriteTransaction` / `ReadTransaction` so callers can compose them
//! into multi-table writes (the resolver enqueues alongside an entity
//! create; the worker promotes alongside a `merge_entity` call).
//!
//! The queue itself is two tables — `MERGE_REVIEW_QUEUE_TABLE` keyed on
//! the proposal id and `MERGE_REVIEW_BY_STATUS_TABLE` for the by-status
//! scan. Both updates happen in the same wtxn so the index never drifts
//! from the primary.

use std::collections::HashMap;
use std::ops::Bound;

use brain_core::{EntityId, MergeId, PredicateId, Statement, StatementObject};
use redb::{ReadTransaction, ReadableTable, WriteTransaction};

use crate::statement::{
    read_evidence_ids, statement_list, StatementListFilter, StatementOpError, DEFAULT_LIST_LIMIT,
};
use crate::tables::merge_review_queue::{
    proposal_status, proposal_tier, MergeReviewProposal, MERGE_REVIEW_BY_STATUS_TABLE,
    MERGE_REVIEW_QUEUE_TABLE,
};
use crate::tables::scope::RowScope;

/// The `(namespace_id, space_id_bytes, proposal_id)` key of a queued
/// proposal.
pub type ProposalKey = (u32, [u8; 16], [u8; 16]);

/// Errors from the review-queue layer. All "row missing" / "wrong
/// state" cases are structured so callers can map them to wire errors
/// without parsing strings.
#[derive(thiserror::Error, Debug)]
pub enum MergeReviewError {
    #[error("redb storage error: {0}")]
    Storage(#[from] redb::StorageError),

    #[error("redb table error: {0}")]
    Table(#[from] redb::TableError),

    #[error("proposal {0:?} not found")]
    NotFound(MergeId),

    #[error("proposal {id:?} is in terminal state {status} — already resolved")]
    AlreadyResolved { id: MergeId, status: u8 },

    /// The ambiguity bookkeeping of a decided reference proposal failed.
    #[error("settling the ambiguity of a reference proposal: {0}")]
    Settlement(#[from] crate::entity::ops::EntityOpError),
}

/// Enqueue a fresh `Pending` merge proposal. The caller mints the
/// `proposal_id` (`MergeId::new()` mints a UUIDv7) and passes the
/// recovered cosine, the tier byte, and a server clock. Returns the
/// proposal id for symmetry with the wire surface.
///
/// Idempotency: if a proposal with the same id already exists, the
/// caller's row replaces it. Callers minting a fresh `MergeId` per
/// resolve attempt avoid the conflict; the worker re-evaluating an
/// existing proposal uses [`update_proposal_status`] instead of
/// re-inserting.
#[allow(clippy::too_many_arguments)]
pub fn enqueue_merge_proposal(
    wtxn: &WriteTransaction,
    scope: RowScope,
    proposal_id: MergeId,
    source: EntityId,
    candidate: EntityId,
    confidence: f32,
    tier_that_proposed: u8,
    now_unix_nanos: u64,
) -> Result<MergeId, MergeReviewError> {
    let row = MergeReviewProposal::new_pending(
        scope,
        proposal_id.to_bytes(),
        source.to_bytes(),
        candidate.to_bytes(),
        confidence,
        tier_that_proposed,
        now_unix_nanos,
    );
    {
        let mut t = wtxn.open_table(MERGE_REVIEW_QUEUE_TABLE)?;
        t.insert(
            &(scope.namespace_id, scope.space_id_bytes, row.proposal_id),
            &row,
        )?;
    }
    {
        let mut s = wtxn.open_table(MERGE_REVIEW_BY_STATUS_TABLE)?;
        s.insert(
            &(
                row.status,
                scope.namespace_id,
                scope.space_id_bytes,
                row.proposal_id,
            ),
            &(),
        )?;
    }
    Ok(proposal_id)
}

/// Read a proposal by id. Returns `Ok(None)` when the row doesn't exist.
pub fn proposal_get(
    rtxn: &ReadTransaction,
    scope: RowScope,
    proposal_id: MergeId,
) -> Result<Option<MergeReviewProposal>, MergeReviewError> {
    let t = rtxn.open_table(MERGE_REVIEW_QUEUE_TABLE)?;
    let row = t
        .get(&(
            scope.namespace_id,
            scope.space_id_bytes,
            proposal_id.to_bytes(),
        ))?
        .map(|g| g.value());
    Ok(row)
}

/// Inside-wtxn variant of [`proposal_get`] for callers driving the txn
/// (worker promotion path needs read + write atomic).
pub fn proposal_get_inside_wtxn(
    wtxn: &WriteTransaction,
    scope: RowScope,
    proposal_id: MergeId,
) -> Result<Option<MergeReviewProposal>, MergeReviewError> {
    let t = wtxn.open_table(MERGE_REVIEW_QUEUE_TABLE)?;
    let row = t
        .get(&(
            scope.namespace_id,
            scope.space_id_bytes,
            proposal_id.to_bytes(),
        ))?
        .map(|g| g.value());
    Ok(row)
}

/// List up to `limit` proposals in the given status. Returns rows in
/// `proposal_id` order (UUIDv7, which is roughly time-ordered).
pub fn list_proposals_by_status(
    rtxn: &ReadTransaction,
    status: u8,
    limit: usize,
) -> Result<Vec<MergeReviewProposal>, MergeReviewError> {
    if limit == 0 {
        return Ok(Vec::new());
    }
    let s = rtxn.open_table(MERGE_REVIEW_BY_STATUS_TABLE)?;
    let q = rtxn.open_table(MERGE_REVIEW_QUEUE_TABLE)?;
    let lo = (status, 0u32, [0u8; 16], [0u8; 16]);
    let hi = (status, u32::MAX, [0xFFu8; 16], [0xFFu8; 16]);
    let mut out: Vec<MergeReviewProposal> = Vec::new();
    for entry in s.range(lo..=hi)? {
        let (k, _) = entry?;
        let (_, namespace_id, space_id_bytes, id_bytes) = k.value();
        if let Some(row) = q
            .get(&(namespace_id, space_id_bytes, id_bytes))?
            .map(|g| g.value())
        {
            out.push(row);
            if out.len() >= limit {
                break;
            }
        }
    }
    Ok(out)
}

/// List up to `limit` proposals in the given status whose tier the
/// ambiguity resolver re-checks by similarity
/// ([`crate::tables::merge_review_queue::proposal_tier::rechecked_by_similarity`]),
/// in `proposal_id` order. A proposal only an operator decides is skipped, so
/// any number of them never crowds the worker's sweep. The scan reads the
/// status index until `limit` rows are kept.
pub fn list_rechecked_proposals_by_status(
    rtxn: &ReadTransaction,
    status: u8,
    limit: usize,
) -> Result<Vec<MergeReviewProposal>, MergeReviewError> {
    use crate::tables::merge_review_queue::proposal_tier::rechecked_by_similarity;
    if limit == 0 {
        return Ok(Vec::new());
    }
    let s = rtxn.open_table(MERGE_REVIEW_BY_STATUS_TABLE)?;
    let q = rtxn.open_table(MERGE_REVIEW_QUEUE_TABLE)?;
    let lo = (status, 0u32, [0u8; 16], [0u8; 16]);
    let hi = (status, u32::MAX, [0xFFu8; 16], [0xFFu8; 16]);
    let mut out: Vec<MergeReviewProposal> = Vec::new();
    for entry in s.range(lo..=hi)? {
        let (k, _) = entry?;
        let (_, namespace_id, space_id_bytes, id_bytes) = k.value();
        let Some(row) = q
            .get(&(namespace_id, space_id_bytes, id_bytes))?
            .map(|g| g.value())
        else {
            continue;
        };
        if !rechecked_by_similarity(row.tier_that_proposed) {
            continue;
        }
        out.push(row);
        if out.len() >= limit {
            break;
        }
    }
    Ok(out)
}

/// List up to `limit` proposals in the given status that the data may accept
/// ([`crate::tables::merge_review_queue::proposal_tier::accepted_by_stated_facts`]),
/// in index order after the key `after` when one is given. A sweep resumes
/// from the last key it read, so every such proposal is visited in turn
/// however many are queued.
pub fn list_stated_fact_proposals_after(
    rtxn: &ReadTransaction,
    status: u8,
    after: Option<ProposalKey>,
    limit: usize,
) -> Result<Vec<MergeReviewProposal>, MergeReviewError> {
    use crate::tables::merge_review_queue::proposal_tier::accepted_by_stated_facts;
    if limit == 0 {
        return Ok(Vec::new());
    }
    let s = rtxn.open_table(MERGE_REVIEW_BY_STATUS_TABLE)?;
    let q = rtxn.open_table(MERGE_REVIEW_QUEUE_TABLE)?;
    let lo = match after {
        Some((namespace_id, space_id_bytes, id_bytes)) => {
            Bound::Excluded((status, namespace_id, space_id_bytes, id_bytes))
        }
        None => Bound::Included((status, 0u32, [0u8; 16], [0u8; 16])),
    };
    let hi = Bound::Included((status, u32::MAX, [0xFFu8; 16], [0xFFu8; 16]));
    let mut out: Vec<MergeReviewProposal> = Vec::new();
    for entry in s.range((lo, hi))? {
        let (k, _) = entry?;
        let (_, namespace_id, space_id_bytes, id_bytes) = k.value();
        let Some(row) = q
            .get(&(namespace_id, space_id_bytes, id_bytes))?
            .map(|g| g.value())
        else {
            continue;
        };
        if !accepted_by_stated_facts(row.tier_that_proposed) {
            continue;
        }
        out.push(row);
        if out.len() >= limit {
            break;
        }
    }
    Ok(out)
}

/// Whether the data states `source` and `candidate` alike, which accepts a
/// [`crate::tables::merge_review_queue::proposal_tier::REFERENCE`] proposal
/// between them without an operator:
///
/// - a current claim of each files the same predicate, polarity and modality
///   with the same object, an entity other than the pair or a value ("Dan
///   works at Acme" and "Daniela works at Acme"), and no memory evidences
///   both claims;
/// - no memory evidences such a shared claim of both: one memory stating the
///   same of both names two individuals ("Dan and Daniela joined Acme");
/// - no current claim of either has the other as its object ("Dan thanked
///   Daniela").
///
/// A shared name or spelling is no evidence. Each side's current claims are
/// read up to [`DEFAULT_LIST_LIMIT`].
pub fn stated_alike(
    rtxn: &ReadTransaction,
    scope: RowScope,
    source: EntityId,
    candidate: EntityId,
) -> Result<bool, StatementOpError> {
    let claims_of = |subject: EntityId| {
        statement_list(
            rtxn,
            scope,
            &StatementListFilter {
                subject: Some(subject),
                current_only: true,
                limit: DEFAULT_LIST_LIMIT,
                ..StatementListFilter::default()
            },
        )
    };
    let ours = claims_of(source)?;
    let theirs = claims_of(candidate)?;
    let names = |claims: &[Statement], other: EntityId| {
        claims
            .iter()
            .any(|claim| claim.object == StatementObject::Entity(other))
    };
    if names(&ours, candidate) || names(&theirs, source) {
        return Ok(false);
    }
    let shareable = |claim: &&Statement| match claim.object {
        StatementObject::Entity(object) => object != source && object != candidate,
        StatementObject::Value(_) => true,
        StatementObject::Memory(_) | StatementObject::Statement(_) => false,
    };
    let mut by_predicate: HashMap<PredicateId, Vec<&Statement>> = HashMap::new();
    for claim in theirs.iter().filter(shareable) {
        by_predicate.entry(claim.predicate).or_default().push(claim);
    }
    let mut alike = false;
    for claim in ours.iter().filter(shareable) {
        let Some(others) = by_predicate.get(&claim.predicate) else {
            continue;
        };
        for other in others.iter().filter(|other| {
            other.object == claim.object
                && other.polarity == claim.polarity
                && other.modality == claim.modality
        }) {
            let ours_cite = read_evidence_ids(rtxn, scope, &claim.evidence)?;
            let theirs_cite = read_evidence_ids(rtxn, scope, &other.evidence)?;
            if ours_cite.iter().any(|memory| theirs_cite.contains(memory)) {
                return Ok(false);
            }
            alike = true;
        }
    }
    Ok(alike)
}

/// List up to `limit` of ONE scope's proposals in the given status, in
/// `proposal_id` order. The `(status, namespace_id, space_id_bytes, …)` index
/// key puts a scope's rows at a contiguous prefix, so the scan starts and ends
/// inside the caller's own tenant and `limit` counts only rows it owns.
///
/// This is the listing an operator gets: a proposal belongs to the
/// `(namespace, space)` that parked it, and no caller sees another's. The
/// deployment-wide [`list_proposals_by_status`] is the sweep the
/// ambiguity-resolver worker runs across every tenant.
pub fn list_proposals_by_status_in_scope(
    rtxn: &ReadTransaction,
    scope: RowScope,
    status: u8,
    limit: usize,
) -> Result<Vec<MergeReviewProposal>, MergeReviewError> {
    if limit == 0 {
        return Ok(Vec::new());
    }
    let s = rtxn.open_table(MERGE_REVIEW_BY_STATUS_TABLE)?;
    let q = rtxn.open_table(MERGE_REVIEW_QUEUE_TABLE)?;
    let lo = (status, scope.namespace_id, scope.space_id_bytes, [0u8; 16]);
    let hi = (
        status,
        scope.namespace_id,
        scope.space_id_bytes,
        [0xFFu8; 16],
    );
    let mut out: Vec<MergeReviewProposal> = Vec::new();
    for entry in s.range(lo..=hi)? {
        let (k, _) = entry?;
        let (_, namespace_id, space_id_bytes, id_bytes) = k.value();
        if let Some(row) = q
            .get(&(namespace_id, space_id_bytes, id_bytes))?
            .map(|g| g.value())
        {
            out.push(row);
            if out.len() >= limit {
                break;
            }
        }
    }
    Ok(out)
}

/// Transition a proposal to a terminal status. Used by the worker
/// (auto-apply / reject / expire) and the admin path (manual approve /
/// reject). Also records the recheck cosine + recheck timestamp so
/// operators see why the worker took the action.
///
/// Idempotency: writing the same terminal status twice produces the
/// same row contents, so re-runs of a worker tick that already promoted
/// a proposal are safe.
///
/// A reference proposal leaving pending is decided: when it was the open
/// entity's last pending proposal, the space counts its ambiguity settled
/// (an open entity merged or discarded first was settled then).
#[allow(clippy::too_many_arguments)]
pub fn update_proposal_status(
    wtxn: &WriteTransaction,
    scope: RowScope,
    proposal_id: MergeId,
    new_status: u8,
    last_recheck_confidence: f32,
    now_unix_nanos: u64,
) -> Result<MergeReviewProposal, MergeReviewError> {
    let id_bytes = proposal_id.to_bytes();
    let current = {
        let t = wtxn.open_table(MERGE_REVIEW_QUEUE_TABLE)?;
        let row = t
            .get(&(scope.namespace_id, scope.space_id_bytes, id_bytes))?
            .map(|g| g.value())
            .ok_or(MergeReviewError::NotFound(proposal_id))?;
        row
    };
    let old_status = current.status;
    let mut next = current;
    next.status = new_status;
    next.last_recheck_confidence = last_recheck_confidence;
    next.last_recheck_unix_nanos = now_unix_nanos;
    if new_status != proposal_status::PENDING {
        next.resolved_at_unix_nanos = now_unix_nanos;
    }
    {
        let mut t = wtxn.open_table(MERGE_REVIEW_QUEUE_TABLE)?;
        t.insert(&(scope.namespace_id, scope.space_id_bytes, id_bytes), &next)?;
    }
    if old_status != new_status {
        let mut s = wtxn.open_table(MERGE_REVIEW_BY_STATUS_TABLE)?;
        s.remove(&(
            old_status,
            scope.namespace_id,
            scope.space_id_bytes,
            id_bytes,
        ))?;
        s.insert(
            &(
                new_status,
                scope.namespace_id,
                scope.space_id_bytes,
                id_bytes,
            ),
            &(),
        )?;
    }
    if old_status == proposal_status::PENDING
        && new_status != proposal_status::PENDING
        && next.tier_that_proposed == proposal_tier::REFERENCE
        && crate::open_reference::review_decided(
            wtxn,
            scope,
            EntityId::from_bytes(next.source_entity),
            EntityId::from_bytes(next.candidate_entity),
        )
        .map_err(crate::entity::ops::EntityOpError::from)?
    {
        crate::space_settlement::SpaceSettlement::record_resolution(
            wtxn,
            &[crate::space_settlement::ResolutionEvent::AmbiguitySettled],
        )
        .map_err(crate::entity::ops::EntityOpError::from)?;
    }
    Ok(next)
}

/// Dismisses the proposal `proposal_id` while it is pending: it is stamped
/// [`proposal_status::DISMISSED`], withdrawn without a decision because one
/// of its pair can no longer become the other, and records no verdict. A
/// missing or decided proposal changes nothing. Returns whether it was
/// pending.
pub fn dismiss_pending_proposal(
    wtxn: &WriteTransaction,
    scope: RowScope,
    proposal_id: MergeId,
    now_unix_nanos: u64,
) -> Result<bool, MergeReviewError> {
    let pending = wtxn
        .open_table(MERGE_REVIEW_QUEUE_TABLE)?
        .get(&(
            scope.namespace_id,
            scope.space_id_bytes,
            proposal_id.to_bytes(),
        ))?
        .map(|row| row.value())
        .filter(|row| row.status == proposal_status::PENDING);
    let Some(row) = pending else {
        return Ok(false);
    };
    update_proposal_status(
        wtxn,
        scope,
        proposal_id,
        proposal_status::DISMISSED,
        row.last_recheck_confidence,
        now_unix_nanos,
    )?;
    Ok(true)
}

/// Review rejects the proposal `proposal_id` at `now_unix_nanos`: it is
/// stamped [`proposal_status::REJECTED`] and its source and candidate are
/// left as they are. A rejected
/// [`proposal_tier::REFERENCE`] proposal is review's verdict that its source
/// and candidate are distinct ([`crate::entity::distinct`]): automatic
/// resolution never merges the one into the other.
///
/// # Errors
/// [`MergeReviewError::NotFound`] for a missing proposal, or the storage
/// error the store reports.
pub fn reject_proposal(
    wtxn: &WriteTransaction,
    scope: RowScope,
    proposal_id: MergeId,
    now_unix_nanos: u64,
) -> Result<MergeReviewProposal, MergeReviewError> {
    let current = proposal_get_inside_wtxn(wtxn, scope, proposal_id)?
        .ok_or(MergeReviewError::NotFound(proposal_id))?;
    let rejected = update_proposal_status(
        wtxn,
        scope,
        proposal_id,
        proposal_status::REJECTED,
        current.last_recheck_confidence,
        now_unix_nanos,
    )?;
    if rejected.tier_that_proposed == proposal_tier::REFERENCE {
        crate::entity::distinct::judge_distinct(
            wtxn,
            scope,
            EntityId::from_bytes(rejected.source_entity),
            EntityId::from_bytes(rejected.candidate_entity),
        )?;
    }
    Ok(rejected)
}

/// Variant for the worker's "no transition — just re-checked, still
/// pending" path. Updates the recheck cosine + timestamp without
/// touching the status index.
pub fn update_proposal_recheck(
    wtxn: &WriteTransaction,
    scope: RowScope,
    proposal_id: MergeId,
    last_recheck_confidence: f32,
    now_unix_nanos: u64,
) -> Result<(), MergeReviewError> {
    let id_bytes = proposal_id.to_bytes();
    let current = {
        let t = wtxn.open_table(MERGE_REVIEW_QUEUE_TABLE)?;
        let row = t
            .get(&(scope.namespace_id, scope.space_id_bytes, id_bytes))?
            .map(|g| g.value())
            .ok_or(MergeReviewError::NotFound(proposal_id))?;
        row
    };
    let mut next = current;
    next.last_recheck_confidence = last_recheck_confidence;
    next.last_recheck_unix_nanos = now_unix_nanos;
    let mut t = wtxn.open_table(MERGE_REVIEW_QUEUE_TABLE)?;
    t.insert(&(scope.namespace_id, scope.space_id_bytes, id_bytes), &next)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use crate::tables::merge_review_queue::proposal_tier;
    use crate::test_support::FixtureGraphWrite;
    use crate::MetadataDb;
    use tempfile::TempDir;

    const NOW: u64 = 1_700_000_000_000_000_000;
    fn scope() -> RowScope {
        RowScope::from_bytes(1, [1u8; 16])
    }

    fn db(dir: &TempDir) -> MetadataDb {
        MetadataDb::open(dir.path().join("metadata.redb")).expect("open")
    }

    #[test]
    fn enqueue_and_list() {
        let dir = TempDir::new().unwrap();
        let d = db(&dir);
        let source = EntityId::new();
        let candidate = EntityId::new();
        let pid = MergeId::new();
        {
            let wtxn = d.write_txn().unwrap();
            enqueue_merge_proposal(
                &wtxn,
                scope(),
                pid,
                source,
                candidate,
                0.82,
                proposal_tier::EMBEDDING,
                NOW,
            )
            .unwrap();
            wtxn.commit().unwrap();
        }
        let rtxn = d.read_txn().unwrap();
        let got = proposal_get(&rtxn, scope(), pid).unwrap().unwrap();
        assert_eq!(got.source_entity, source.to_bytes());
        assert_eq!(got.candidate_entity, candidate.to_bytes());
        assert!((got.confidence - 0.82).abs() < 1e-6);
        assert!(got.is_pending());

        let pending = list_proposals_by_status(&rtxn, proposal_status::PENDING, 10).unwrap();
        assert_eq!(pending.len(), 1);
        assert_eq!(pending[0].proposal_id, pid.to_bytes());
    }

    #[test]
    fn update_promotes_status_and_flips_index() {
        let dir = TempDir::new().unwrap();
        let d = db(&dir);
        let pid = MergeId::new();
        {
            let wtxn = d.write_txn().unwrap();
            enqueue_merge_proposal(
                &wtxn,
                scope(),
                pid,
                EntityId::new(),
                EntityId::new(),
                0.82,
                proposal_tier::EMBEDDING,
                NOW,
            )
            .unwrap();
            wtxn.commit().unwrap();
        }
        {
            let wtxn = d.write_txn().unwrap();
            let updated = update_proposal_status(
                &wtxn,
                scope(),
                pid,
                proposal_status::AUTO_APPLIED,
                0.97,
                NOW + 60_000_000_000,
            )
            .unwrap();
            assert_eq!(updated.status, proposal_status::AUTO_APPLIED);
            assert!((updated.last_recheck_confidence - 0.97).abs() < 1e-6);
            assert_eq!(updated.resolved_at_unix_nanos, NOW + 60_000_000_000);
            wtxn.commit().unwrap();
        }
        let rtxn = d.read_txn().unwrap();
        let pending = list_proposals_by_status(&rtxn, proposal_status::PENDING, 10).unwrap();
        assert!(pending.is_empty());
        let auto = list_proposals_by_status(&rtxn, proposal_status::AUTO_APPLIED, 10).unwrap();
        assert_eq!(auto.len(), 1);
        assert_eq!(auto[0].proposal_id, pid.to_bytes());
    }

    #[test]
    fn update_recheck_keeps_index() {
        let dir = TempDir::new().unwrap();
        let d = db(&dir);
        let pid = MergeId::new();
        {
            let wtxn = d.write_txn().unwrap();
            enqueue_merge_proposal(
                &wtxn,
                scope(),
                pid,
                EntityId::new(),
                EntityId::new(),
                0.82,
                proposal_tier::EMBEDDING,
                NOW,
            )
            .unwrap();
            wtxn.commit().unwrap();
        }
        {
            let wtxn = d.write_txn().unwrap();
            update_proposal_recheck(&wtxn, scope(), pid, 0.85, NOW + 1_000_000_000).unwrap();
            wtxn.commit().unwrap();
        }
        let rtxn = d.read_txn().unwrap();
        let got = proposal_get(&rtxn, scope(), pid).unwrap().unwrap();
        assert_eq!(got.status, proposal_status::PENDING);
        assert!((got.last_recheck_confidence - 0.85).abs() < 1e-6);
        assert_eq!(got.last_recheck_unix_nanos, NOW + 1_000_000_000);
        let pending = list_proposals_by_status(&rtxn, proposal_status::PENDING, 10).unwrap();
        assert_eq!(pending.len(), 1);
    }

    #[test]
    fn update_unknown_proposal_errors() {
        let dir = TempDir::new().unwrap();
        let d = db(&dir);
        let wtxn = d.write_txn().unwrap();
        let err = update_proposal_status(
            &wtxn,
            scope(),
            MergeId::new(),
            proposal_status::APPROVED,
            0.5,
            NOW,
        )
        .unwrap_err();
        assert!(matches!(err, MergeReviewError::NotFound(_)));
    }

    /// Files `subject predicate object`, evidenced by `memory`.
    fn claim(
        db: &MetadataDb,
        scope: RowScope,
        subject: EntityId,
        predicate: PredicateId,
        object: StatementObject,
        memory: u64,
    ) {
        use brain_core::{
            EvidenceEntry, EvidenceRef, ExtractorId, SourceGroup, StatementId, StatementKind,
            SubjectRef,
        };
        let memory = brain_core::MemoryId::pack(scope.namespace_id, memory, 1);
        {
            use crate::tables::memory::{MemoryMetadata, MemorySubject, MEMORIES_TABLE};
            let wtxn = FixtureGraphWrite::begin(db, scope, NOW);
            let row = MemoryMetadata::new_active(
                memory,
                brain_core::NamespaceId::from(scope.namespace_id),
                brain_core::SpaceId::from(scope.space_id_bytes),
                brain_core::SessionId::NONE,
                1,
                1,
                Some(MemorySubject::new(crate::tables::entity_mention::FIXTURE_SUBJECT).unwrap()),
                brain_core::TrustTier::Observed,
                brain_core::MemoryKind::Episodic,
                [0; 16],
                0.5,
                0,
                NOW,
            );
            wtxn.open_table(MEMORIES_TABLE)
                .unwrap()
                .insert(memory.to_be_bytes(), row)
                .unwrap();
            wtxn.track_memory(memory);
            wtxn.publish();
        }
        let statement = Statement::new_root(
            StatementId::new(),
            StatementKind::Fact,
            SubjectRef::Entity(subject),
            predicate,
            object,
            brain_core::Polarity::Affirmed,
            brain_core::TrustTier::Observed,
            brain_core::WriterChannel::first_party(1),
            0.9,
            EvidenceRef::inline_from_slice(&[EvidenceEntry {
                memory_id: memory,
                source_group: SourceGroup::from_group_id(1),
                confidence_milli: 900,
                timestamp_unix_nanos: NOW,
                extractor_id: ExtractorId::default(),
            }]),
            ExtractorId::from(0),
            NOW,
            1,
        );
        let wtxn = FixtureGraphWrite::begin(db, scope, NOW);
        crate::statement::crud::statement_create(
            &wtxn,
            scope,
            brain_core::SessionId::NONE,
            &statement,
            NOW,
        )
        .unwrap();
        wtxn.publish();
    }

    #[test]
    fn a_pair_is_stated_alike_by_the_same_fact_from_separate_memories_only() {
        // Two entities are one individual by data when separate memories
        // state the same fact of each; a shared spelling, one memory stating
        // it of both, or a fact relating the two never is.
        let dir = TempDir::new().unwrap();
        let scope = RowScope::from_bytes(brain_core::NamespaceId::SYSTEM.raw(), [0xAB; 16]);
        let d = crate::test_support::open_fixture_store(
            dir.path().join("metadata.redb"),
            scope.namespace_id,
        );
        let subject = crate::tables::entity_mention::SubjectId::from_bytes([0x11; 16]);
        let mut keys = crate::tables::entity_mention::InMemoryEntityKeys::new([0x5A; 32]);
        keys.admit_subject(subject, [0x11; 32]);
        let entity = |name: &str| {
            let entity = brain_core::Entity::new_active(
                EntityId::new(),
                brain_core::EntityTypeId(6),
                name.to_owned(),
                crate::entity::ops::normalize_name(name),
                NOW,
            );
            let wtxn = d.write_txn().unwrap();
            crate::entity::ops::entity_put_named(
                &wtxn,
                &keys,
                scope,
                &entity,
                Some(subject),
                brain_core::SessionId::NONE,
                brain_core::MemoryId::from_raw(1),
                NOW,
            )
            .unwrap();
            wtxn.commit().unwrap();
            entity.id
        };
        let wtxn = d.write_txn().unwrap();
        let works_at = crate::schema::predicate::predicate_intern(
            &wtxn,
            crate::tables::scope::DeclScope::base("test"),
            "works_at",
            Some(brain_core::StatementKind::Fact),
            1,
            1,
            "",
            false,
            NOW,
        )
        .unwrap();
        wtxn.commit().unwrap();
        let alike = |source: EntityId, candidate: EntityId| {
            stated_alike(&d.read_txn().unwrap(), scope, source, candidate).unwrap()
        };
        let (short, full, employer) = (entity("Dan"), entity("Daniela"), entity("Acme"));
        assert!(!alike(short, full), "spelling alone");
        claim(
            &d,
            scope,
            short,
            works_at,
            StatementObject::Entity(employer),
            1,
        );
        assert!(!alike(short, full), "one side's fact");
        claim(
            &d,
            scope,
            full,
            works_at,
            StatementObject::Entity(employer),
            2,
        );
        assert!(alike(short, full), "the same fact from separate memories");
        assert!(alike(full, short), "either direction");

        let (left, right, team) = (entity("Kim"), entity("Kimberly"), entity("Lumen"));
        claim(&d, scope, left, works_at, StatementObject::Entity(team), 3);
        claim(&d, scope, right, works_at, StatementObject::Entity(team), 3);
        assert!(!alike(left, right), "one memory stating it of both");

        let (thanker, thanked, office) = (entity("健太"), entity("健太郎"), entity("札幌支社"));
        claim(
            &d,
            scope,
            thanker,
            works_at,
            StatementObject::Entity(office),
            4,
        );
        claim(
            &d,
            scope,
            thanked,
            works_at,
            StatementObject::Entity(office),
            5,
        );
        claim(
            &d,
            scope,
            thanker,
            works_at,
            StatementObject::Entity(thanked),
            6,
        );
        assert!(!alike(thanker, thanked), "a fact relating the two");
    }

    #[test]
    fn the_stated_fact_scan_resumes_after_the_last_proposal_it_read() {
        let dir = TempDir::new().unwrap();
        let d = db(&dir);
        let mut ids = Vec::new();
        {
            let wtxn = d.write_txn().unwrap();
            for tier in [
                proposal_tier::REFERENCE,
                proposal_tier::EMBEDDING,
                proposal_tier::REFERENCE,
                proposal_tier::REFERENCE,
            ] {
                let pid = MergeId::new();
                enqueue_merge_proposal(
                    &wtxn,
                    scope(),
                    pid,
                    EntityId::new(),
                    EntityId::new(),
                    1.0,
                    tier,
                    NOW,
                )
                .unwrap();
                if tier == proposal_tier::REFERENCE {
                    ids.push(pid.to_bytes());
                }
            }
            wtxn.commit().unwrap();
        }
        ids.sort_unstable();
        let rtxn = d.read_txn().unwrap();
        let page = |after| {
            list_stated_fact_proposals_after(&rtxn, proposal_status::PENDING, after, 2)
                .unwrap()
                .into_iter()
                .map(|row| row.proposal_id)
                .collect::<Vec<_>>()
        };
        let first = page(None);
        assert_eq!(first, ids[..2]);
        let last = (scope().namespace_id, scope().space_id_bytes, first[1]);
        assert_eq!(page(Some(last)), ids[2..]);
    }
}
