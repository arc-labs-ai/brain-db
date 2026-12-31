//! Admin reconciliation requests and HTTP extraction payloads.

use crate::envelope::request::{WireMemoryId, WireUuid};

/// `EXTRACT_BACKFILL` admin op — re-enqueue existing memories for the
/// three-tier extractor pipeline. Used after enabling the extractor
/// worker on an already-populated shard or after a fresh schema upload.
///
/// The selector chooses what to enqueue; the handler iterates the
/// `memories` redb table (filtered by selector), reads the matching
/// `texts` row, and pushes `(memory_id, text)` onto the per-shard
/// ExtractorWorker channel via `WriterHandle::enqueue_for_extraction`.
/// Already-extracted memories are still re-enqueued — the worker's own
/// `skip_already_extracted` audit probe deduplicates downstream.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExtractBackfillRequest {
    pub selector: BackfillSelector,
}

/// Which memories to re-extract.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum BackfillSelector {
    /// Enqueue a single memory by id. Errors if the row doesn't exist
    /// on the targeted shard.
    Memory(WireMemoryId),
    /// Enqueue every active memory with `created_at_unix_nanos >=
    /// since_unix_nanos`. Pass `0` to mean "from the beginning".
    Since { since_unix_nanos: u64 },
    /// Enqueue every active memory in the shard.
    All,
}

/// Ack for [`ExtractBackfillRequest`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ExtractBackfillResponse {
    /// Memories the handler successfully pushed onto the queue.
    pub enqueued: u64,
    /// Memories that were considered but skipped — channel full,
    /// missing text, tombstoned, or (for `Memory(id)`) not found.
    pub skipped: u64,
}

/// `ADMIN_LIST_PENDING_CONTRADICTIONS` (0x0178) request — list open
/// Fact-vs-Fact contradictions awaiting operator reconciliation. A
/// `limit` of 0 means the server default.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AdminListPendingContradictionsRequest {
    pub limit: u32,
}

/// One open contradiction: ≥2 coexisting current Facts on the same
/// `(subject, predicate)` with distinct objects.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ContradictionAuditView {
    #[serde(with = "crate::cbor::byte_array16")]
    pub audit_id: WireUuid,
    #[serde(with = "crate::cbor::byte_array16")]
    pub subject_id: WireUuid,
    pub predicate_id: u32,
    #[serde(with = "crate::cbor::vec_byte_array16")]
    pub contradicting_statement_ids: Vec<WireUuid>,
    pub detected_at_unix_nanos: u64,
    /// 0 = Pending (the list only ever returns Pending rows).
    pub outcome: u8,
}

/// `ADMIN_LIST_PENDING_CONTRADICTIONS` (0x01F8) response — the full open
/// set, bounded by the request `limit`. Returned in a single frame (the
/// reconciliation queue is small), not streamed.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct AdminListPendingContradictionsResponse {
    pub contradictions: Vec<ContradictionAuditView>,
}

/// `ADMIN_LIST_MERGE_PROPOSALS` (0x0170) request — list the caller's
/// Pending entity-merge proposals. A `limit` of 0 means the server
/// default.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AdminListMergeProposalsRequest {
    pub limit: u32,
}

/// One queued entity-merge proposal: a candidate pair the resolver scored
/// in the review band — close enough not to discard, not close enough to
/// merge. `source` and `candidate` are not survivor and merged; which
/// survives is decided only if the proposal is approved.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct MergeProposalView {
    #[serde(with = "crate::cbor::byte_array16")]
    pub proposal_id: WireUuid,
    #[serde(with = "crate::cbor::byte_array16")]
    pub source_entity: WireUuid,
    #[serde(with = "crate::cbor::byte_array16")]
    pub candidate_entity: WireUuid,
    /// Resolver score at the time the proposal was parked.
    pub confidence: f32,
    pub tier_that_proposed: u8,
    /// Proposal status byte; the listing returns Pending rows only.
    pub status: u8,
    pub proposed_at_unix_nanos: u64,
    /// Score the last resolver sweep computed, and when. Zero when no
    /// sweep has visited the proposal yet — together they are what shows
    /// an operator why a proposal is sticking in Pending.
    pub last_recheck_confidence: f32,
    pub last_recheck_unix_nanos: u64,
    /// Zero while the proposal is Pending.
    pub resolved_at_unix_nanos: u64,
}

/// `ADMIN_LIST_MERGE_PROPOSALS` (0x01F0) response — the caller's Pending
/// set, bounded by the request `limit`. One frame: the review queue is
/// small, so it is not streamed.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct AdminListMergeProposalsResponse {
    pub proposals: Vec<MergeProposalView>,
}

/// `ADMIN_APPROVE_MERGE` (0x0171) request — apply a Pending proposal.
/// The underlying entity merge and the proposal's terminal stamp land in
/// one transaction. Refused when the proposal is unknown to the caller's
/// scope or already terminal.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AdminApproveMergeRequest {
    #[serde(with = "crate::cbor::byte_array16")]
    pub proposal_id: WireUuid,
}

/// `ADMIN_APPROVE_MERGE` (0x01F1) response — the proposal decided and the
/// merge-log row the merge wrote.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct AdminApproveMergeResponse {
    #[serde(with = "crate::cbor::byte_array16")]
    pub proposal_id: WireUuid,
    #[serde(with = "crate::cbor::byte_array16")]
    pub audit_id: WireUuid,
}

/// `ADMIN_REJECT_MERGE` (0x0172) request — stamp a Pending proposal
/// Rejected. The source and candidate entities are left untouched.
/// Refused when the proposal is unknown to the caller's scope or already
/// terminal.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AdminRejectMergeRequest {
    #[serde(with = "crate::cbor::byte_array16")]
    pub proposal_id: WireUuid,
}

/// `ADMIN_REJECT_MERGE` (0x01F2) response — the proposal stamped.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct AdminRejectMergeResponse {
    #[serde(with = "crate::cbor::byte_array16")]
    pub proposal_id: WireUuid,
}
