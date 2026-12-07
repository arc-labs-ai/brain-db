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
use crate::handlers::txn::{TxnAuthority, TxnStore};

/// Copies the authorized transaction's buffered writes into a bounded RECALL input.
/// Refuses with the transaction error when the txn is not active for this authority.
/// On any refusal `inputs` may hold a partial overlay, and the caller discards it.
pub fn attach_recall_overlay(
    store: &TxnStore,
    authority: &TxnAuthority,
    txn_id: [u8; 16],
    inputs: &mut ExactRecallInputs<'_>,
) -> Result<(), OpError> {
    store.with_scoped_buffer(txn_id, authority, |buf| {
        inputs.attach_txn_overlay();
        let mut encodes: Vec<_> = buf.encodes.iter().collect();
        encodes.sort_by_key(|encode| encode.memory_id);
        for encode in encodes {
            let edges = encode
                .edges
                .iter()
                .map(|edge| (edge.kind, edge.target, edge.weight))
                .collect();
            inputs
                .overlay_encode(
                    encode.metadata.clone(),
                    encode.text.clone(),
                    encode.vector,
                    edges,
                )
                .map_err(map_overlay_error)?;
        }
        let mut links: Vec<_> = buf.links.iter().collect();
        links.sort_by_key(|link| (link.source, link.kind, link.target));
        for link in links {
            inputs
                .overlay_link(link.source, link.kind, link.target, link.weight)
                .map_err(map_overlay_error)?;
        }
        let mut unlinks: Vec<_> = buf.unlinked_edges.iter().copied().collect();
        unlinks.sort_unstable();
        for (source, kind, target) in unlinks {
            inputs
                .overlay_unlink(source, kind, target)
                .map_err(map_overlay_error)?;
        }
        let mut tombstones: Vec<_> = buf.tombstoned.iter().copied().collect();
        tombstones.sort_unstable();
        for id in tombstones {
            inputs.overlay_tombstone(id).map_err(map_overlay_error)?;
        }
        Ok(())
    })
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
