//! Build an `ExecutorContext` clone attached to a `TxnSnapshot`
//! reflecting the current state of an active txn's buffer.
//!
//! The snapshot is read-only; PLAN/REASON/RECALL consult it to layer
//! pending writes on committed state without touching redb
//! (read-your-writes within a txn).

use std::collections::HashSet;
use std::sync::Arc;

use brain_planner::executor::{ExactRecallInputs, QueryExecutionError};
use brain_planner::{ExecutorContext, PendingMemorySnapshot, TxnSnapshot};
use brain_protocol::ops::memory::RecallTraceOverlay;

use crate::context::OpsContext;
use crate::error::OpError;
use crate::handlers::txn::{PendingEdgeState, TxnAuthority, TxnBuffer, TxnStore};

/// Copies the authorized transaction's buffered writes into a bounded RECALL input.
/// Records the frontier of that buffer read and discards partial overlays on refusal.
pub fn attach_recall_overlay<'a>(
    store: &TxnStore,
    authority: &TxnAuthority,
    txn_id: [u8; 16],
    mut inputs: ExactRecallInputs<'a>,
) -> Result<ExactRecallInputs<'a>, OpError> {
    let trace = store.with_scoped_buffer(txn_id, authority, |buf| {
        let trace = RecallTraceOverlay {
            transaction_id: txn_id,
            frontier: u64::from(buf.ops_count()),
        };
        overlay_buffer(buf, &mut inputs)?;
        Ok(trace)
    })?;
    Ok(inputs.with_trace_overlay(trace))
}

/// Feeds the buffer's ENCODEs, then each edge the transaction touched with its last state, then
/// its tombstones, so the overlay sees the edges commit leaves.
fn overlay_buffer(buf: &TxnBuffer, inputs: &mut ExactRecallInputs<'_>) -> Result<(), OpError> {
    inputs.attach_txn_overlay();
    for encode in &buf.encodes {
        inputs
            .overlay_encode(
                encode.metadata.clone(),
                encode.text.clone(),
                encode.vector,
                Vec::new(),
                encode.source_context.clone(),
            )
            .map_err(map_overlay_error)?;
    }
    for edge in buf.pending_edges() {
        match edge.state {
            PendingEdgeState::Linked { weight } => {
                inputs.overlay_link(edge.source, edge.kind, edge.target, weight)
            }
            PendingEdgeState::Unlinked => {
                inputs.overlay_unlink(edge.source, edge.kind, edge.target)
            }
        }
        .map_err(map_overlay_error)?;
    }
    let mut tombstones: Vec<_> = buf.tombstoned.iter().copied().collect();
    tombstones.sort_unstable();
    for id in tombstones {
        inputs.overlay_tombstone(id).map_err(map_overlay_error)?;
    }
    Ok(())
}

fn map_overlay_error(error: QueryExecutionError) -> OpError {
    match error {
        QueryExecutionError::Records(
            cause @ brain_planner::executor::ResidentSpaceRecordsError::SearchBudget { .. },
        ) => OpError::RecallQuota(cause),
        QueryExecutionError::Records(cause) => OpError::space_records(cause, |cause| {
            OpError::RecallPlan(QueryExecutionError::Records(cause))
        }),
        error => OpError::RecallPlan(error),
    }
}

/// Refuses a `txn_id` that [`build_executor_with_lens`] would refuse, with the
/// same error, without copying the buffer. A request checks this before any
/// slow preparation, so an unknown or finished transaction costs no embed and
/// is never reported as a timeout.
pub fn validate_lens(ctx: &OpsContext, txn_id: Option<[u8; 16]>) -> Result<(), OpError> {
    match txn_id {
        Some(txn_id) => ctx.validate_transaction_active(txn_id),
        None => Ok(()),
    }
}

/// Build a clone of `ctx.executor` with a snapshot of the txn's
/// buffer attached. Returns the original executor if `txn_id` is
/// `None`. Errors with `TxnNotFound` if the id is unknown, evicted, or owned
/// by another connection; `TxnExpired` if its retained entry is no longer Active.
pub fn build_executor_with_lens(
    ctx: &OpsContext,
    txn_id: Option<[u8; 16]>,
) -> Result<ExecutorContext, OpError> {
    let Some(txn_id) = txn_id else {
        return Ok(ctx.executor.clone());
    };
    ctx.validate_transaction_active(txn_id)?;
    let snap = ctx.with_transaction_buffer(txn_id, |buf| Ok(txn_snapshot(buf)))?;
    Ok(ctx.executor.clone().with_txn(Arc::new(snap)))
}

/// The buffer as PLAN and REASON read it: each edge the transaction leaves linked, with its last
/// weight, and each edge it leaves unlinked, as directed rows in both orientations for a
/// symmetric kind; its pending memories and tombstones.
pub fn txn_snapshot(buf: &TxnBuffer) -> TxnSnapshot {
    let mut pending_links = Vec::new();
    let mut pending_unlinks = HashSet::new();
    for edge in buf.pending_edges() {
        match edge.state {
            PendingEdgeState::Linked { weight } => pending_links.extend(
                edge.rows()
                    .map(|(source, kind, target)| (source, kind, target, weight)),
            ),
            PendingEdgeState::Unlinked => pending_unlinks.extend(edge.rows()),
        }
    }
    let pending_memories = buf
        .encodes
        .iter()
        .map(|enc| {
            (
                enc.memory_id,
                PendingMemorySnapshot {
                    vector: enc.vector,
                    salience: enc.salience_initial,
                    kind: enc.kind,
                    session_id: enc.session_id,
                    created_at_unix_nanos: enc.created_at_unix_nanos,
                },
            )
        })
        .collect();
    TxnSnapshot {
        pending_links,
        pending_unlinks,
        pending_memories,
        tombstoned: buf.tombstoned.clone(),
    }
}

#[cfg(test)]
mod tests {
    use brain_core::{EdgeKind, MemoryId, SpaceId};

    use super::*;
    use crate::handlers::txn::{BufferedLink, BufferedUnlink};

    fn id(raw: u128) -> MemoryId {
        MemoryId::from_raw(raw)
    }

    fn link(buf: &mut TxnBuffer, source: u128, kind: EdgeKind, target: u128, weight: f32) {
        buf.push_link(BufferedLink {
            source: id(source),
            target: id(target),
            kind,
            weight,
            request_id: [0; 16],
            request_hash: [0; 32],
            created_at_unix_nanos: 0,
            space_id: SpaceId(uuid::Uuid::nil()),
        })
        .unwrap();
    }

    fn unlink(buf: &mut TxnBuffer, source: u128, kind: EdgeKind, target: u128) {
        buf.push_unlink(BufferedUnlink {
            source: id(source),
            target: id(target),
            kind,
            request_id: [0; 16],
            request_hash: [0; 32],
            created_at_unix_nanos: 0,
            space_id: SpaceId(uuid::Uuid::nil()),
        })
        .unwrap();
        buf.mark_edge_unlinked(id(source), kind, id(target));
    }

    fn overlaid(buf: &TxnBuffer, from: u128) -> Vec<(EdgeKind, MemoryId, f32)> {
        let mut inputs = ExactRecallInputs::new("cue", None, 0.0);
        overlay_buffer(buf, &mut inputs).unwrap();
        inputs.pending_edges_from(id(from))
    }

    #[test]
    fn recall_overlay_admission_refusal_is_backpressure() {
        use brain_planner::executor::{ResidentSpaceRecordsError, SpaceAccessError};

        let busy = map_overlay_error(QueryExecutionError::Records(
            ResidentSpaceRecordsError::Access(SpaceAccessError::ReadersAtCapacity),
        ));
        assert!(
            matches!(
                busy,
                OpError::SpaceWriteBackpressure {
                    cause: crate::error::BackpressureCause::Busy,
                    ..
                }
            ),
            "{busy:?}"
        );
        let fault = map_overlay_error(QueryExecutionError::Records(
            ResidentSpaceRecordsError::InvalidWalCursor,
        ));
        assert!(matches!(fault, OpError::RecallPlan(_)), "{fault:?}");
    }

    #[test]
    fn recall_overlay_unlink_then_link_keeps_edge() {
        let mut buf = TxnBuffer::default();
        unlink(&mut buf, 1, EdgeKind::References, 2);
        link(&mut buf, 1, EdgeKind::References, 2, 0.7);
        assert_eq!(overlaid(&buf, 1), [(EdgeKind::References, id(2), 0.7)]);
    }

    #[test]
    fn recall_overlay_link_then_unlink_drops_edge() {
        let mut buf = TxnBuffer::default();
        link(&mut buf, 1, EdgeKind::SimilarTo, 2, 0.7);
        unlink(&mut buf, 2, EdgeKind::SimilarTo, 1);
        assert!(overlaid(&buf, 1).is_empty());
        assert!(overlaid(&buf, 2).is_empty());
    }

    #[test]
    fn recall_overlay_keeps_last_link_weight_and_symmetric_target() {
        let mut buf = TxnBuffer::default();
        link(&mut buf, 1, EdgeKind::SimilarTo, 2, 0.3);
        link(&mut buf, 1, EdgeKind::SimilarTo, 2, 0.8);
        assert_eq!(overlaid(&buf, 1), [(EdgeKind::SimilarTo, id(2), 0.8)]);
        assert_eq!(overlaid(&buf, 2), [(EdgeKind::SimilarTo, id(1), 0.8)]);
    }

    #[test]
    fn executor_snapshot_holds_the_resolved_edges() {
        let mut buf = TxnBuffer::default();
        unlink(&mut buf, 1, EdgeKind::References, 2);
        link(&mut buf, 1, EdgeKind::References, 2, 0.3);
        link(&mut buf, 1, EdgeKind::References, 2, 0.7);
        link(&mut buf, 3, EdgeKind::SimilarTo, 4, 0.5);
        unlink(&mut buf, 4, EdgeKind::SimilarTo, 3);
        link(&mut buf, 5, EdgeKind::SimilarTo, 6, 0.9);
        let snap = txn_snapshot(&buf);
        assert_eq!(
            snap.pending_links,
            [
                (id(1), EdgeKind::References, id(2), 0.7),
                (id(5), EdgeKind::SimilarTo, id(6), 0.9),
                (id(6), EdgeKind::SimilarTo, id(5), 0.9),
            ]
        );
        assert_eq!(
            snap.pending_unlinks,
            HashSet::from([
                (id(4), EdgeKind::SimilarTo, id(3)),
                (id(3), EdgeKind::SimilarTo, id(4)),
            ])
        );
    }
}
