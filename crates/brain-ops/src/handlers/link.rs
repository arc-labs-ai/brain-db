//! LINK and UNLINK validation and preview for an exact space generation.

use crate::clock::now_unix_nanos;
use brain_core::edges::edge::EdgeWeight;
use brain_core::{EdgeKind, MemoryId, RequestId};
use brain_planner::{executor::ResidentSpaceRead, LinkOp, UnlinkOp};
use brain_protocol::envelope::request::{EdgeKindWire, LinkRequest, UnlinkRequest};
use brain_protocol::envelope::response::{LinkResponse, UnlinkResponse};

use crate::apply::edge::EndpointRefusal;
use crate::context::OpsContext;
use crate::error::OpError;
use crate::handlers::forget::GenerationRows;
use crate::state::idempotency::{hash_link_request, hash_unlink_request};
use crate::txn::{BufferedLink, BufferedReplay, BufferedUnlink, TxnBuffer};

pub async fn handle_link(
    req: LinkRequest,
    request_id: [u8; 16],
    ctx: &OpsContext,
) -> Result<LinkResponse, OpError> {
    validated_link_weight(&req)?;
    let (txn_id, reader) = exact_transaction(ctx, req.txn_id)?;
    handle_link_in_txn(req, request_id, txn_id, ctx, reader)
}

pub async fn handle_unlink(
    req: UnlinkRequest,
    request_id: [u8; 16],
    ctx: &OpsContext,
) -> Result<UnlinkResponse, OpError> {
    validate_unlink(&req)?;
    let (txn_id, reader) = exact_transaction(ctx, req.txn_id)?;
    handle_unlink_in_txn(req, request_id, txn_id, ctx, reader)
}

fn exact_transaction(
    ctx: &OpsContext,
    txn_id: Option<[u8; 16]>,
) -> Result<([u8; 16], &ResidentSpaceRead), OpError> {
    let txn_id = txn_id.ok_or(OpError::TxnNotFound)?;
    let reader = ctx
        .transaction_space_reader(txn_id)?
        .ok_or(OpError::TxnNotFound)?;
    Ok((txn_id, reader))
}

fn link_read_error(error: impl std::fmt::Display) -> OpError {
    OpError::ExecError(brain_planner::ExecError::MetadataReadFailed(
        error.to_string(),
    ))
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum TransactionEndpointState {
    Active,
    Missing,
    Forgotten,
}

fn transaction_endpoint_state(
    lifecycle: brain_planner::executor::ResidentMemoryLifecycle,
) -> TransactionEndpointState {
    match lifecycle {
        brain_planner::executor::ResidentMemoryLifecycle::Missing => {
            TransactionEndpointState::Missing
        }
        brain_planner::executor::ResidentMemoryLifecycle::Active => {
            TransactionEndpointState::Active
        }
        brain_planner::executor::ResidentMemoryLifecycle::SoftForgotten
        | brain_planner::executor::ResidentMemoryLifecycle::HardForgotten => {
            TransactionEndpointState::Forgotten
        }
    }
}

fn exact_endpoint_states(
    reader: &impl GenerationRows,
    source: MemoryId,
    target: MemoryId,
) -> Result<[TransactionEndpointState; 2], OpError> {
    Ok([
        transaction_endpoint_state(reader.memory_lifecycle(source).map_err(link_read_error)?),
        transaction_endpoint_state(reader.memory_lifecycle(target).map_err(link_read_error)?),
    ])
}

fn handle_link_in_txn(
    req: LinkRequest,
    request_id: [u8; 16],
    txn_id: [u8; 16],
    ctx: &OpsContext,
    reader: &ResidentSpaceRead,
) -> Result<LinkResponse, OpError> {
    let source = MemoryId::from(req.source);
    let target = MemoryId::from(req.target);
    let kind = EdgeKind::from(req.kind);
    let op = LinkOp {
        request_id: RequestId::from(request_id),
        source,
        target,
        kind,
        weight: req.weight,
        space_id: ctx.executor.caller_space,
    };
    let request_hash = hash_link_request(&op);

    let replay = |buf: &mut TxnBuffer| {
        if let Some(prior) = buf.request_hashes.get(&request_id) {
            if prior != &request_hash {
                return Err(OpError::Conflict(
                    "link in-txn request_id replay with different params".into(),
                ));
            }
            if let Some(BufferedReplay::Link {
                source,
                target,
                kind,
                weight,
                created_at_unix_nanos,
                already_existed,
            }) = buf.request_id_cache.get(&request_id)
            {
                return Ok(Some(LinkResponse {
                    source: (*source).into(),
                    target: (*target).into(),
                    kind: EdgeKindWire::from(*kind),
                    weight: *weight,
                    created_at_unix_nanos: *created_at_unix_nanos,
                    already_existed: *already_existed,
                }));
            }
        }
        Ok(None)
    };
    let cached = ctx.with_transaction_buffer(txn_id, |buf| {
        let cached = replay(buf)?;
        if cached.is_none() {
            buf.check_capacity_for_push()?;
        }
        Ok(cached)
    })?;
    if let Some(resp) = cached {
        return Ok(resp);
    }

    let committed = exact_endpoint_states(reader, source, target)?;
    let committed_has = !committed.contains(&TransactionEndpointState::Forgotten)
        && reader
            .memory_edge_exists(source, kind, target)
            .map_err(link_read_error)?;
    ctx.with_transaction_buffer(txn_id, |buf| {
        if let Some(response) = replay(buf)? {
            return Ok(response);
        }
        for (role, id, state) in [
            ("source", source, committed[0]),
            ("target", target, committed[1]),
        ] {
            if buf.tombstoned.contains(&id) {
                return Err(EndpointRefusal::NotFound.into_op_error(role, id));
            }
            match state {
                TransactionEndpointState::Active => {}
                TransactionEndpointState::Forgotten => {
                    return Err(EndpointRefusal::Forgotten.into_op_error(role, id));
                }
                TransactionEndpointState::Missing
                    if buf.encodes_memory_in(id, ctx.executor.caller_space) => {}
                TransactionEndpointState::Missing => {
                    return Err(EndpointRefusal::NotFound.into_op_error(role, id));
                }
            }
        }
        let already_existed = buf.edge_exists(source, kind, target, committed_has);
        let created_at = now_unix_nanos();
        buf.push_link(BufferedLink {
            source,
            target,
            kind,
            weight: req.weight,
            request_id,
            request_hash,
            created_at_unix_nanos: created_at,
            space_id: ctx.executor.caller_space,
        })?;
        buf.request_hashes.insert(request_id, request_hash);
        buf.request_id_cache.insert(
            request_id,
            BufferedReplay::Link {
                source,
                target,
                kind,
                weight: req.weight,
                created_at_unix_nanos: created_at,
                already_existed,
            },
        );
        Ok(LinkResponse {
            source: source.into(),
            target: target.into(),
            kind: EdgeKindWire::from(kind),
            weight: req.weight,
            created_at_unix_nanos: created_at,
            already_existed,
        })
    })
}

fn handle_unlink_in_txn(
    req: UnlinkRequest,
    request_id: [u8; 16],
    txn_id: [u8; 16],
    ctx: &OpsContext,
    reader: &ResidentSpaceRead,
) -> Result<UnlinkResponse, OpError> {
    let source = MemoryId::from(req.source);
    let target = MemoryId::from(req.target);
    let kind = EdgeKind::from(req.kind);
    let op = UnlinkOp {
        request_id: RequestId::from(request_id),
        source,
        target,
        kind,
        space_id: ctx.executor.caller_space,
    };
    let request_hash = hash_unlink_request(&op);

    let cached = ctx.with_transaction_buffer(txn_id, |buf| {
        if let Some(prior) = buf.request_hashes.get(&request_id) {
            if prior != &request_hash {
                return Err(OpError::Conflict(
                    "unlink in-txn request_id replay with different params".into(),
                ));
            }
            if let Some(BufferedReplay::Unlink {
                source,
                target,
                kind,
                removed,
            }) = buf.request_id_cache.get(&request_id)
            {
                return Ok(Some(UnlinkResponse {
                    source: (*source).into(),
                    target: (*target).into(),
                    kind: EdgeKindWire::from(*kind),
                    removed: *removed,
                }));
            }
        }
        Ok(None)
    })?;
    if let Some(resp) = cached {
        return Ok(resp);
    }

    // Reject the 1001st op now — replay-cache hits still replay, but
    // a fresh UNLINK against a full buffer fails fast.
    ctx.with_transaction_buffer(txn_id, |buf| buf.check_capacity_for_push())?;

    // Decide `removed` at preview time. The transaction's last LINK or
    // owned UNLINK of the edge decides whether it exists; an edge the
    // transaction has not touched exists when it is committed. A
    // committed edge counts only when the caller owns both endpoints, so
    // the preview answers for a foreign edge exactly as it answers for an
    // absent one.
    // When the caller owns both endpoints through committed memories or buffered ENCODEs,
    // UNLINK marks the edge identity even if the edge is absent, so Forget excludes a later
    // LINK of that identity from its removal count and the transaction lens hides it.
    let ownership = exact_endpoint_states(reader, source, target)?
        .map(|state| state == TransactionEndpointState::Active);
    let committed_has = ownership == [true; 2]
        && reader
            .memory_edge_exists(source, kind, target)
            .map_err(link_read_error)?;
    let created_at = now_unix_nanos();
    let buffered = BufferedUnlink {
        source,
        target,
        kind,
        request_id,
        request_hash,
        created_at_unix_nanos: created_at,
        space_id: ctx.executor.caller_space,
    };
    let removed = ctx.with_transaction_buffer(txn_id, |buf| {
        let removed = buf.edge_exists(source, kind, target, committed_has);
        let owns_endpoints = [source, target]
            .into_iter()
            .zip(ownership)
            .all(|(id, owned)| owned || buf.encodes_memory_in(id, ctx.executor.caller_space));
        buf.push_unlink(buffered)?;
        if owns_endpoints {
            buf.mark_edge_unlinked(source, kind, target);
        }
        buf.request_hashes.insert(request_id, request_hash);
        buf.request_id_cache.insert(
            request_id,
            BufferedReplay::Unlink {
                source,
                target,
                kind,
                removed,
            },
        );
        Ok(removed)
    })?;

    Ok(UnlinkResponse {
        source: source.into(),
        target: target.into(),
        kind: EdgeKindWire::from(kind),
        removed,
    })
}

/// Validate a LINK's arguments and answer its stored weight.
pub fn validated_link_weight(req: &LinkRequest) -> Result<f32, OpError> {
    let weight = EdgeWeight::new(req.weight, EdgeKind::from(req.kind))
        .map_err(|err| OpError::InvalidRequest(format!("LINK {err}")))?
        .get();
    validate_distinct_endpoints("LINK", req.source, req.target)?;
    Ok(weight)
}

/// Validate an UNLINK's arguments.
pub fn validate_unlink(req: &UnlinkRequest) -> Result<(), OpError> {
    validate_distinct_endpoints("UNLINK", req.source, req.target)
}

/// Whether a LINK of two memories of one exact generation replaces an
/// existing edge. Both endpoints must be live memories of that generation;
/// a missing or foreign endpoint is NotFound, a forgotten one is refused.
pub fn exact_link_replaces_edge(
    reader: &impl GenerationRows,
    source: MemoryId,
    kind: EdgeKind,
    target: MemoryId,
) -> Result<bool, OpError> {
    let states = exact_endpoint_states(reader, source, target)?;
    for (role, id, state) in [("source", source, states[0]), ("target", target, states[1])] {
        match state {
            TransactionEndpointState::Active => {}
            TransactionEndpointState::Missing => {
                return Err(EndpointRefusal::NotFound.into_op_error(role, id));
            }
            TransactionEndpointState::Forgotten => {
                return Err(EndpointRefusal::Forgotten.into_op_error(role, id));
            }
        }
    }
    reader
        .memory_edge_exists(source, kind, target)
        .map_err(link_read_error)
}

/// Whether an UNLINK in one exact generation removes an edge. An edge whose
/// endpoints are not both live memories of the generation is not the
/// caller's to remove and answers like an absent edge.
pub fn exact_unlink_removes_edge(
    reader: &impl GenerationRows,
    source: MemoryId,
    kind: EdgeKind,
    target: MemoryId,
) -> Result<bool, OpError> {
    let owned = exact_endpoint_states(reader, source, target)?
        .iter()
        .all(|state| *state == TransactionEndpointState::Active);
    Ok(owned
        && reader
            .memory_edge_exists(source, kind, target)
            .map_err(link_read_error)?)
}

/// An edge joins two memories, so its endpoints must differ.
///
/// Every edge kind reads as a claim about one memory relative to another —
/// "caused", "followed by", "contradicts" — and none of them says anything
/// when both ends are the same row. Refusing the pair here keeps the degenerate
/// edge out of the graph entirely rather than leaving every traversal and
/// ranking path to recognise and skip it.
fn validate_distinct_endpoints(op: &str, source: u128, target: u128) -> Result<(), OpError> {
    if source == target {
        return Err(OpError::InvalidRequest(format!(
            "{op} source and target are the same memory ({source}); an edge joins two memories"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_edge_to_the_same_memory_is_refused() {
        // Every edge kind reads as a claim about one memory relative to
        // another, so both ends being the same row is not a weak edge — it is
        // not an edge.
        for op in ["LINK", "UNLINK"] {
            let err = validate_distinct_endpoints(op, 42, 42).expect_err("must refuse");
            assert!(
                matches!(err, OpError::InvalidRequest(ref m) if m.contains("same memory")),
                "{op} gave {err:?}"
            );
        }
    }

    /// A read permit on the generation decides LINK and UNLINK from the
    /// generation's own rows: two live memories with no edge between them
    /// link without replacing one and unlink nothing; an unknown endpoint is
    /// NotFound for LINK and removes nothing for UNLINK.
    #[test]
    fn a_read_permit_decides_link_from_the_generation() {
        let (_root, _resident, reader) =
            crate::handlers::recall::tests::recall_test_resident_holding(2);
        let (first, second) = (MemoryId::pack(7, 1, 1), MemoryId::pack(7, 2, 1));
        let unknown = MemoryId::pack(7, 3, 1);
        assert!(!exact_link_replaces_edge(&reader, first, EdgeKind::Caused, second).unwrap());
        assert!(!exact_unlink_removes_edge(&reader, first, EdgeKind::Caused, second).unwrap());
        assert!(matches!(
            exact_link_replaces_edge(&reader, first, EdgeKind::Caused, unknown),
            Err(OpError::NotFound { .. })
        ));
        assert!(!exact_unlink_removes_edge(&reader, unknown, EdgeKind::Caused, second).unwrap());
    }

    #[test]
    fn distinct_endpoints_are_accepted() {
        validate_distinct_endpoints("LINK", 1, 2).expect("distinct ids are an edge");
        validate_distinct_endpoints("UNLINK", 2, 1).expect("direction does not matter here");
    }
}
