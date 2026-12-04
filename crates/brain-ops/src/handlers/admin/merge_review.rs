//! Operator surface for the merge-review queue, reachable through
//! `ADMIN_LIST_MERGE_PROPOSALS`, `ADMIN_APPROVE_MERGE`, and
//! `ADMIN_REJECT_MERGE`. Dispatch requires ADMIN permission; each handler
//! scopes proposals to the caller's `(namespace, space)`.
//!
//! Approve and reject submit `Phase::ApproveMerge` / `Phase::RejectMerge`
//! through the unified writer. Approval commits the underlying
//! `merge_entity` and the proposal's terminal stamp in one redb transaction;
//! rejection stamps the proposal without changing its entities. Listing
//! is a plain read.
//!
//! The ambiguity-resolver worker promotes proposals on its own cadence
//! through its own write path, stamping `AutoApplied`.

use crate::clock::now_unix_nanos;
use brain_core::MergeId;
use brain_metadata::entity::merge::{MergeActor, DEFAULT_MERGE_GRACE_NANOS};
use brain_metadata::entity::review::{list_proposals_by_status_in_scope, proposal_get};
use brain_metadata::tables::merge_review_queue::{proposal_status, MergeReviewProposal};
use brain_planner::ExecError;

use crate::context::OpsContext;
use crate::error::OpError;
use crate::handlers::writer_handle::real_writer_handle;
use crate::write::{Phase, PhaseAck, Write, WriteId};

/// Default grace window for an admin-approved merge (matches
/// `DEFAULT_MERGE_GRACE_NANOS` from the metadata layer, expressed in
/// seconds for the Phase wire shape).
pub const DEFAULT_ADMIN_APPROVE_GRACE_SECS: u64 = DEFAULT_MERGE_GRACE_NANOS / 1_000_000_000;

/// Soft cap on the number of proposals returned by `list_pending_proposals`.
/// Operators paginating through more than this should bump the limit
/// (the underlying redb range scan is cheap; the cap exists to prevent
/// a runaway response on a misbehaving deployment).
pub const DEFAULT_LIST_LIMIT: usize = 256;

/// Snapshot of one queued proposal — what the admin tooling renders.
#[derive(Debug, Clone)]
pub struct MergeProposalView {
    pub proposal_id: [u8; 16],
    pub source_entity: [u8; 16],
    pub candidate_entity: [u8; 16],
    pub confidence: f32,
    pub tier_that_proposed: u8,
    pub status: u8,
    pub proposed_at_unix_nanos: u64,
    pub last_recheck_confidence: f32,
    pub last_recheck_unix_nanos: u64,
    pub resolved_at_unix_nanos: u64,
}

impl From<MergeReviewProposal> for MergeProposalView {
    fn from(p: MergeReviewProposal) -> Self {
        Self {
            proposal_id: p.proposal_id,
            source_entity: p.source_entity,
            candidate_entity: p.candidate_entity,
            confidence: p.confidence,
            tier_that_proposed: p.tier_that_proposed,
            status: p.status,
            proposed_at_unix_nanos: p.proposed_at_unix_nanos,
            last_recheck_confidence: p.last_recheck_confidence,
            last_recheck_unix_nanos: p.last_recheck_unix_nanos,
            resolved_at_unix_nanos: p.resolved_at_unix_nanos,
        }
    }
}

/// Ack returned from an admin-approve.
#[derive(Debug, Clone)]
pub struct ApproveMergeAck {
    pub proposal_id: [u8; 16],
    pub audit_id: [u8; 16],
}

/// List the caller's Pending proposals on the merge-review queue, up to
/// `limit`. Pass `None` for the spec default. A proposal belongs to the
/// `(namespace, space)` the resolver parked it under, so the listing covers
/// the caller's own scope and no other tenant's.
pub async fn handle_admin_list_merge_proposals(
    limit: Option<usize>,
    ctx: &OpsContext,
) -> Result<Vec<MergeProposalView>, OpError> {
    let limit = limit.unwrap_or(DEFAULT_LIST_LIMIT);
    let scope =
        brain_metadata::RowScope::new(ctx.executor.caller_namespace, ctx.executor.caller_space);
    let rows = {
        let rtxn = ctx
            .executor
            .tenant_store()?
            .read_txn()
            .map_err(|e| OpError::Internal(format!("read_txn: {e}")))?;
        list_proposals_by_status_in_scope(&rtxn, scope, proposal_status::PENDING, limit)
            .map_err(|e| OpError::Internal(format!("list_proposals: {e}")))?
    };
    Ok(rows.into_iter().map(MergeProposalView::from).collect())
}

/// Approve a Pending merge proposal. Builds a `Phase::ApproveMerge` and
/// submits through the writer, so the underlying `merge_entity` call
/// lands in one wtxn alongside the proposal's terminal stamp.
pub async fn handle_admin_approve_merge(
    proposal_id: MergeId,
    request_id: brain_core::RequestId,
    ctx: &OpsContext,
) -> Result<ApproveMergeAck, OpError> {
    {
        let rtxn = ctx
            .executor
            .tenant_store()?
            .read_txn()
            .map_err(|e| OpError::Internal(format!("read_txn: {e}")))?;
        let scope =
            brain_metadata::RowScope::new(ctx.executor.caller_namespace, ctx.executor.caller_space);
        let row = proposal_get(&rtxn, scope, proposal_id)
            .map_err(|e| OpError::Internal(format!("proposal_get: {e}")))?;
        let Some(row) = row else {
            return Err(OpError::NotFound {
                what: "merge_proposal",
                detail: format!("{proposal_id:?}"),
            });
        };
        if row.is_terminal() {
            return Err(OpError::Conflict(format!(
                "proposal already in terminal state {}",
                row.status
            )));
        }
    }

    let now = now_unix_nanos();
    let actor = MergeActor::Space(ctx.executor.caller_space.into());
    let phase = Phase::ApproveMerge {
        proposal_id,
        actor,
        grace_seconds: DEFAULT_ADMIN_APPROVE_GRACE_SECS,
        at_unix_nanos: now,
    };
    let write = Write::single(
        WriteId::from_request(request_id, ctx.executor.caller_space),
        ctx.executor.caller_space,
        phase,
    )
    .with_namespace(ctx.executor.caller_namespace)
    .with_request_hash(hash_approve_merge_request(proposal_id));
    let real_writer = real_writer_handle(ctx)?;
    let ack = real_writer
        .submit(write)
        .await
        .map_err(ExecError::WriterFailed)?;
    match ack.single_phase() {
        PhaseAck::MergeProposalApproved {
            proposal_id: pid,
            audit_id,
        } => Ok(ApproveMergeAck {
            proposal_id: pid.to_bytes(),
            audit_id: audit_id.to_bytes(),
        }),
        other => Err(OpError::PermanentFault(format!(
            "unexpected phase ack for ApproveMerge: {other:?}"
        ))),
    }
}

/// Reject a Pending merge proposal. Stamps Rejected; doesn't touch the
/// source / candidate entities.
pub async fn handle_admin_reject_merge(
    proposal_id: MergeId,
    request_id: brain_core::RequestId,
    ctx: &OpsContext,
) -> Result<(), OpError> {
    {
        let rtxn = ctx
            .executor
            .tenant_store()?
            .read_txn()
            .map_err(|e| OpError::Internal(format!("read_txn: {e}")))?;
        let scope =
            brain_metadata::RowScope::new(ctx.executor.caller_namespace, ctx.executor.caller_space);
        let row = proposal_get(&rtxn, scope, proposal_id)
            .map_err(|e| OpError::Internal(format!("proposal_get: {e}")))?;
        let Some(row) = row else {
            return Err(OpError::NotFound {
                what: "merge_proposal",
                detail: format!("{proposal_id:?}"),
            });
        };
        if row.is_terminal() {
            return Err(OpError::Conflict(format!(
                "proposal already in terminal state {}",
                row.status
            )));
        }
    }

    let now = now_unix_nanos();
    let phase = Phase::RejectMerge {
        proposal_id,
        at_unix_nanos: now,
    };
    let write = Write::single(
        WriteId::from_request(request_id, ctx.executor.caller_space),
        ctx.executor.caller_space,
        phase,
    )
    .with_namespace(ctx.executor.caller_namespace)
    .with_request_hash(hash_reject_merge_request(proposal_id));
    let real_writer = real_writer_handle(ctx)?;
    let ack = real_writer
        .submit(write)
        .await
        .map_err(ExecError::WriterFailed)?;
    match ack.single_phase() {
        PhaseAck::MergeProposalRejected { .. } => Ok(()),
        other => Err(OpError::PermanentFault(format!(
            "unexpected phase ack for RejectMerge: {other:?}"
        ))),
    }
}

/// BLAKE3 over the canonical approve fields. Excludes `request_id` (the
/// cache key) and the apply timestamp, which varies per retry: a retry of
/// the same approval must hash identically or the writer reads it as a
/// different request.
fn hash_approve_merge_request(proposal_id: MergeId) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"admin_approve_merge:");
    h.update(&proposal_id.to_bytes());
    h.update(&DEFAULT_ADMIN_APPROVE_GRACE_SECS.to_le_bytes());
    *h.finalize().as_bytes()
}

/// BLAKE3 over the canonical reject fields. Excludes `request_id` (the
/// cache key) and the apply timestamp so retries hash identically.
fn hash_reject_merge_request(proposal_id: MergeId) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"admin_reject_merge:");
    h.update(&proposal_id.to_bytes());
    *h.finalize().as_bytes()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::handlers::entity::entity_handler_test_context;
    use crate::test_support::run_in_glommio;

    #[test]
    fn approve_unknown_proposal_returns_proposal_not_found() {
        run_in_glommio(|| async {
            let dir = tempfile::tempdir().unwrap();
            let ctx = entity_handler_test_context(dir.path());
            let result =
                handle_admin_approve_merge(MergeId::new(), brain_core::RequestId::new(), &ctx)
                    .await;
            assert!(matches!(
                result,
                Err(OpError::NotFound {
                    what: "merge_proposal",
                    ..
                })
            ));
        });
    }
}
