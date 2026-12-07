//! Build an `ExecutorContext` clone attached to a `TxnSnapshot`
//! reflecting the current state of an active txn's buffer.
//!
//! The snapshot is read-only; PLAN/REASON/RECALL consult it to layer
//! pending writes on committed state without touching redb
//! (read-your-writes within a txn).

use std::sync::Arc;

use brain_planner::executor::{ExactRecallInputs, QueryExecutionError};
use brain_planner::{ExecutorContext, PendingMemorySnapshot, TxnSnapshot};

use crate::context::OpsContext;
use crate::error::OpError;
use crate::handlers::txn::{TxnAuthority, TxnBuffer, TxnBufferOperation, TxnStore};

/// Copies the authorized transaction's buffered writes into a bounded RECALL input.
/// Refuses with the transaction error when the txn is not active for this authority.
/// On any refusal `inputs` may hold a partial overlay, and the caller discards it.
pub fn attach_recall_overlay(
    store: &TxnStore,
    authority: &TxnAuthority,
    txn_id: [u8; 16],
    inputs: &mut ExactRecallInputs<'_>,
) -> Result<(), OpError> {
    store.with_scoped_buffer(txn_id, authority, |buf| overlay_buffer(buf, inputs))
}

/// Feeds the buffer's ENCODEs, LINKs and UNLINKs to the overlay in operation order, so a later
/// LINK or UNLINK of an edge overrides an earlier one as it does at commit. An UNLINK enters the
/// overlay only when it marked the edge in the buffer.
fn overlay_buffer(buf: &TxnBuffer, inputs: &mut ExactRecallInputs<'_>) -> Result<(), OpError> {
    inputs.attach_txn_overlay();
    for operation in buf.ordered_operations()? {
        match operation {
            TxnBufferOperation::Encode(encode) => {
                let edges = encode
                    .edges
                    .iter()
                    .map(|edge| (edge.kind, edge.target, edge.weight))
                    .collect();
                inputs.overlay_encode(
                    encode.metadata.clone(),
                    encode.text.clone(),
                    encode.vector,
                    edges,
                )
            }
            TxnBufferOperation::Link(link) => {
                inputs.overlay_link(link.source, link.kind, link.target, link.weight)
            }
            TxnBufferOperation::Unlink(unlink)
                if buf.edge_is_unlinked(unlink.source, unlink.kind, unlink.target) =>
            {
                inputs.overlay_unlink(unlink.source, unlink.kind, unlink.target)
            }
            TxnBufferOperation::Unlink(_) | TxnBufferOperation::Forget(_) => Ok(()),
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
        error => OpError::RecallPlan(error),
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
    let snap = ctx.with_transaction_buffer(txn_id, |buf| {
        let mut pending_links: Vec<(
            brain_core::MemoryId,
            brain_core::EdgeKind,
            brain_core::MemoryId,
            f32,
        )> = buf
            .links
            .iter()
            .map(|l| (l.source, l.kind, l.target, l.weight))
            .collect();
        // Inline encode-edges are also pending links.
        for enc in &buf.encodes {
            for edge in &enc.edges {
                pending_links.push((enc.memory_id, edge.kind, edge.target, edge.weight));
            }
        }
        let mut pending_memories = std::collections::HashMap::new();
        for enc in &buf.encodes {
            pending_memories.insert(
                enc.memory_id,
                PendingMemorySnapshot {
                    vector: enc.vector,
                    salience: enc.salience_initial,
                    kind: enc.kind,
                    session_id: enc.session_id,
                    created_at_unix_nanos: enc.created_at_unix_nanos,
                },
            );
        }
        Ok(TxnSnapshot {
            pending_links,
            pending_unlinks: buf.unlinked_edges.clone(),
            pending_memories,
            tombstoned: buf.tombstoned.clone(),
        })
    })?;
    Ok(ctx.executor.clone().with_txn(Arc::new(snap)))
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
}
