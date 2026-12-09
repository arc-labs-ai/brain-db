//! LINK / UNLINK handlers — submit Link / Unlink phases through the
//! unified writer; in-TXN ops buffer for later commit.

use crate::clock::now_unix_nanos;
use brain_core::edges::edge::EdgeWeight;
use brain_core::{EdgeKind, EdgeKindRef, MemoryId, NodeRef, RequestId};
use brain_planner::{LinkOp, UnlinkOp, WriterError};
use brain_protocol::envelope::request::{EdgeKindWire, LinkRequest, UnlinkRequest};
use brain_protocol::envelope::response::{LinkResponse, UnlinkResponse};
use redb::ReadableTable;

use crate::apply::edge::{require_live_owned_endpoint, EndpointRefusal};
use crate::context::OpsContext;
use crate::error::OpError;
use crate::handlers::forget::GenerationRows;
use crate::handlers::writer_handle::real_writer_handle;
use crate::state::idempotency::{hash_link_request, hash_unlink_request};
use crate::txn::{BufferedLink, BufferedReplay, BufferedUnlink, TxnBuffer};
use crate::write::{Phase, PhaseAck, Write, WriteId};

pub async fn handle_link(req: LinkRequest, ctx: &OpsContext) -> Result<LinkResponse, OpError> {
    let kind = EdgeKind::from(req.kind);
    let weight = EdgeWeight::new(req.weight, kind)
        .map_err(|err| OpError::InvalidRequest(format!("LINK {err}")))?
        .get();
    validate_distinct_endpoints("LINK", req.source, req.target)?;

    if let Some(txn_id) = req.txn_id {
        return handle_link_in_txn(req, txn_id, ctx).await;
    }

    let source = MemoryId::from(req.source);
    let target = MemoryId::from(req.target);

    let real_writer = real_writer_handle(ctx)?;
    let write_id =
        WriteId::from_request(RequestId::from(req.request_id), ctx.executor.caller_space);
    let request_hash = hash_link_request(&LinkOp {
        request_id: RequestId::from(req.request_id),
        source,
        target,
        kind,
        weight,
        space_id: ctx.executor.caller_space,
    });

    // Idempotency replay short-circuit + conflict detection.
    match real_writer.idempotency_lookup(write_id, Some(request_hash)) {
        crate::writer::submit::CacheLookup::Hit(_cached) => {
            // Idempotency replay: mirror the original
            // outcome transparently. The original was a successful
            // insert, so `already_existed=false` — same shape as the
            // first response. No fresh write — counts don't bump again
            // because submit returns early before apply_link runs.
            return Ok(LinkResponse {
                source: source.into(),
                target: target.into(),
                kind: EdgeKindWire::from(kind),
                weight,
                created_at_unix_nanos: 0,
                already_existed: false,
            });
        }
        crate::writer::submit::CacheLookup::Conflict => {
            return Err(map_writer_err(WriterError::Conflict(
                "link request_id replay with different params".into(),
            )));
        }
        crate::writer::submit::CacheLookup::Miss => {}
    }

    // Validate endpoints + compute already_existed in one rtxn. The
    // wire response needs `already_existed` to distinguish a fresh
    // edge from an overwrite, and the submit ack doesn't surface it.
    let already_existed = peek_link_state(ctx, source, target, kind)?;

    let created_at = now_unix_nanos();
    let phase = Phase::Link {
        from: NodeRef::Memory(source),
        to: NodeRef::Memory(target),
        kind: EdgeKindRef::Builtin(kind),
        weight,
        origin: brain_metadata::tables::edge::origin::EXPLICIT,
        derived_by: brain_metadata::tables::edge::derived_by::CLIENT,
        disambiguator: brain_metadata::tables::edge::zero_disambiguator(),
        created_at_unix_nanos: created_at,
    };
    let write = Write::single(write_id, ctx.executor.caller_space, phase)
        .with_namespace(ctx.executor.caller_namespace)
        .with_request_hash(request_hash);
    let ack = real_writer.submit(write).await.map_err(map_writer_err)?;

    // Project the single PhaseAck back into the wire shape.
    debug_assert!(matches!(ack.single_phase(), PhaseAck::Linked));
    Ok(LinkResponse {
        source: source.into(),
        target: target.into(),
        kind: EdgeKindWire::from(kind),
        weight,
        created_at_unix_nanos: created_at,
        already_existed,
    })
}

/// Validate both endpoints and check for an existing edge in one read transaction.
fn peek_link_state(
    ctx: &OpsContext,
    source: MemoryId,
    target: MemoryId,
    kind: EdgeKind,
) -> Result<bool, OpError> {
    let rtxn = ctx.executor.tenant_store()?.read_txn().map_err(|e| {
        OpError::ExecError(brain_planner::ExecError::MetadataReadFailed(e.to_string()))
    })?;
    let mem_t = rtxn
        .open_table(brain_metadata::tables::memory::MEMORIES_TABLE)
        .map_err(|e| {
            OpError::ExecError(brain_planner::ExecError::MetadataReadFailed(e.to_string()))
        })?;
    let caller =
        brain_metadata::RowScope::new(ctx.executor.caller_namespace, ctx.executor.caller_space);
    for (role, id) in [("source", source), ("target", target)] {
        require_live_owned_endpoint(&mem_t, caller, id)
            .map_err(link_read_error)?
            .map_err(|refusal| refusal.into_op_error(role, id))?;
    }

    let edges_t = rtxn
        .open_table(brain_metadata::tables::edge::EDGES_TABLE)
        .map_err(|e| {
            OpError::ExecError(brain_planner::ExecError::MetadataReadFailed(e.to_string()))
        })?;
    let key = brain_metadata::tables::edge::EdgeKey {
        from: NodeRef::Memory(source),
        kind: EdgeKindRef::Builtin(kind),
        to: NodeRef::Memory(target),
        disambiguator: brain_metadata::tables::edge::zero_disambiguator(),
    }
    .encode();
    let found = {
        let found = edges_t
            .get(key.as_slice())
            .map_err(link_read_error)?
            .is_some();
        found
    };
    Ok(found)
}

fn link_read_error(error: impl std::fmt::Display) -> OpError {
    OpError::ExecError(brain_planner::ExecError::MetadataReadFailed(
        error.to_string(),
    ))
}

pub async fn handle_unlink(
    req: UnlinkRequest,
    ctx: &OpsContext,
) -> Result<UnlinkResponse, OpError> {
    validate_distinct_endpoints("UNLINK", req.source, req.target)?;

    if let Some(txn_id) = req.txn_id {
        return handle_unlink_in_txn(req, txn_id, ctx).await;
    }
    let source = MemoryId::from(req.source);
    let target = MemoryId::from(req.target);
    let kind = EdgeKind::from(req.kind);

    let real_writer = real_writer_handle(ctx)?;
    let write_id =
        WriteId::from_request(RequestId::from(req.request_id), ctx.executor.caller_space);
    let request_hash = hash_unlink_request(&UnlinkOp {
        request_id: RequestId::from(req.request_id),
        source,
        target,
        kind,
        space_id: ctx.executor.caller_space,
    });

    match real_writer.idempotency_lookup(write_id, Some(request_hash)) {
        crate::writer::submit::CacheLookup::Hit(_cached) => {
            // Replay mirrors the original outcome. The first call had
            // an existing edge to remove (otherwise it would have been
            // a no-op and stamped removed=false; we only stamp the
            // cache after the wtxn commits, so the first call's ack
            // existing means it actually removed something).
            return Ok(UnlinkResponse {
                source: source.into(),
                target: target.into(),
                kind: EdgeKindWire::from(kind),
                removed: true,
            });
        }
        crate::writer::submit::CacheLookup::Conflict => {
            return Err(map_writer_err(WriterError::Conflict(
                "unlink request_id replay with different params".into(),
            )));
        }
        crate::writer::submit::CacheLookup::Miss => {}
    }

    // Peek the edge to compute `removed`: the wire response needs to
    // distinguish a real delete from a no-op, and apply_unlink doesn't
    // surface it on its phase ack. The peek is scoped the way the apply
    // guard is, so an edge the caller does not own reports `removed: false`
    // — the answer an absent edge gets — and the flag is never an existence
    // oracle over another tenant's graph.
    let removed = committed_endpoint_ownership(ctx, source, target)? == [true, true]
        && peek_edge_exists(ctx, source, target, kind)?;

    let phase = Phase::Unlink {
        from: NodeRef::Memory(source),
        to: NodeRef::Memory(target),
        kind: EdgeKindRef::Builtin(kind),
        disambiguator: brain_metadata::tables::edge::zero_disambiguator(),
    };
    let write = Write::single(write_id, ctx.executor.caller_space, phase)
        .with_namespace(ctx.executor.caller_namespace)
        .with_request_hash(request_hash);
    let ack = real_writer.submit(write).await.map_err(map_writer_err)?;
    debug_assert!(matches!(ack.single_phase(), PhaseAck::Unlinked));
    Ok(UnlinkResponse {
        source: source.into(),
        target: target.into(),
        kind: EdgeKindWire::from(kind),
        removed,
    })
}

/// Whether the caller's `(namespace, space)` owns each committed endpoint.
/// An endpoint that is missing, or owned by another
/// tenant, answers `false` — the same answer, so a caller learns nothing
/// about ids outside its own scope. UNLINK uses this to decide whether the
/// edge is its to report on at all; the apply layer re-asks inside the write
/// txn as the authoritative guard.
fn committed_endpoint_ownership(
    ctx: &OpsContext,
    source: MemoryId,
    target: MemoryId,
) -> Result<[bool; 2], OpError> {
    let rtxn = ctx.executor.tenant_store()?.read_txn().map_err(|e| {
        OpError::ExecError(brain_planner::ExecError::MetadataReadFailed(e.to_string()))
    })?;
    let mem_t = rtxn
        .open_table(brain_metadata::tables::memory::MEMORIES_TABLE)
        .map_err(|e| {
            OpError::ExecError(brain_planner::ExecError::MetadataReadFailed(e.to_string()))
        })?;
    let caller =
        brain_metadata::RowScope::new(ctx.executor.caller_namespace, ctx.executor.caller_space);
    let owned = |id: MemoryId| -> bool {
        mem_t
            .get(id.to_be_bytes())
            .ok()
            .flatten()
            .map(|g| g.value())
            .is_some_and(|m| caller.owns(m.namespace_id, m.space_id_bytes))
    };
    Ok([owned(source), owned(target)])
}

fn transaction_link_endpoint_states(
    ctx: &OpsContext,
    txn_id: [u8; 16],
    source: MemoryId,
    target: MemoryId,
) -> Result<[TransactionEndpointState; 2], OpError> {
    if let Some(reader) = ctx.transaction_space_reader(txn_id)? {
        return exact_endpoint_states(reader, source, target);
    }
    let rtxn = ctx
        .executor
        .tenant_store()?
        .read_txn()
        .map_err(link_read_error)?;
    let mem_t = rtxn
        .open_table(brain_metadata::tables::memory::MEMORIES_TABLE)
        .map_err(link_read_error)?;
    let caller =
        brain_metadata::RowScope::new(ctx.executor.caller_namespace, ctx.executor.caller_space);
    let mut states = [TransactionEndpointState::Missing; 2];
    for (index, id) in [source, target].into_iter().enumerate() {
        states[index] =
            match require_live_owned_endpoint(&mem_t, caller, id).map_err(link_read_error)? {
                Ok(()) => TransactionEndpointState::Active,
                Err(EndpointRefusal::NotFound) => TransactionEndpointState::Missing,
                Err(EndpointRefusal::Forgotten) => TransactionEndpointState::Forgotten,
            };
    }
    Ok(states)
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

fn transaction_endpoint_ownership(
    ctx: &OpsContext,
    txn_id: [u8; 16],
    source: MemoryId,
    target: MemoryId,
) -> Result<[bool; 2], OpError> {
    if let Some(reader) = ctx.transaction_space_reader(txn_id)? {
        return Ok(exact_endpoint_states(reader, source, target)?
            .map(|state| state == TransactionEndpointState::Active));
    }
    committed_endpoint_ownership(ctx, source, target)
}

fn transaction_edge_exists(
    ctx: &OpsContext,
    txn_id: [u8; 16],
    source: MemoryId,
    kind: EdgeKind,
    target: MemoryId,
) -> Result<bool, OpError> {
    if let Some(reader) = ctx.transaction_space_reader(txn_id)? {
        return reader
            .memory_edge_exists(source, kind, target)
            .map_err(link_read_error);
    }
    peek_edge_exists(ctx, source, target, kind)
}

/// Read EDGES_TABLE for the (source, kind, target) tuple. Returns
/// `true` if the canonical forward row exists. Used by handle_unlink
/// to compute the `removed` wire flag pre-submit.
fn peek_edge_exists(
    ctx: &OpsContext,
    source: MemoryId,
    target: MemoryId,
    kind: EdgeKind,
) -> Result<bool, OpError> {
    let rtxn = ctx.executor.tenant_store()?.read_txn().map_err(|e| {
        OpError::ExecError(brain_planner::ExecError::MetadataReadFailed(e.to_string()))
    })?;
    let edges_t = rtxn
        .open_table(brain_metadata::tables::edge::EDGES_TABLE)
        .map_err(|e| {
            OpError::ExecError(brain_planner::ExecError::MetadataReadFailed(e.to_string()))
        })?;
    let key = brain_metadata::tables::edge::EdgeKey {
        from: NodeRef::Memory(source),
        kind: EdgeKindRef::Builtin(kind),
        to: NodeRef::Memory(target),
        disambiguator: brain_metadata::tables::edge::zero_disambiguator(),
    }
    .encode();
    let hit = edges_t.get(key.as_slice()).ok().flatten();
    Ok(hit.is_some())
}

async fn handle_link_in_txn(
    req: LinkRequest,
    txn_id: [u8; 16],
    ctx: &OpsContext,
) -> Result<LinkResponse, OpError> {
    ctx.validate_transaction_active(txn_id)?;

    let source = MemoryId::from(req.source);
    let target = MemoryId::from(req.target);
    let kind = EdgeKind::from(req.kind);
    let op = LinkOp {
        request_id: RequestId::from(req.request_id),
        source,
        target,
        kind,
        weight: req.weight,
        space_id: ctx.executor.caller_space,
    };
    let request_hash = hash_link_request(&op);

    let replay = |buf: &mut TxnBuffer| {
        if let Some(prior) = buf.request_hashes.get(&req.request_id) {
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
            }) = buf.request_id_cache.get(&req.request_id)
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

    let committed = transaction_link_endpoint_states(ctx, txn_id, source, target)?;
    let committed_has = !committed.contains(&TransactionEndpointState::Forgotten)
        && transaction_edge_exists(ctx, txn_id, source, kind, target)?;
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
            request_id: req.request_id,
            request_hash,
            created_at_unix_nanos: created_at,
            space_id: ctx.executor.caller_space,
        })?;
        buf.request_hashes.insert(req.request_id, request_hash);
        buf.request_id_cache.insert(
            req.request_id,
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

async fn handle_unlink_in_txn(
    req: UnlinkRequest,
    txn_id: [u8; 16],
    ctx: &OpsContext,
) -> Result<UnlinkResponse, OpError> {
    ctx.validate_transaction_active(txn_id)?;

    let source = MemoryId::from(req.source);
    let target = MemoryId::from(req.target);
    let kind = EdgeKind::from(req.kind);
    let op = UnlinkOp {
        request_id: RequestId::from(req.request_id),
        source,
        target,
        kind,
        space_id: ctx.executor.caller_space,
    };
    let request_hash = hash_unlink_request(&op);

    let cached = ctx.with_transaction_buffer(txn_id, |buf| {
        if let Some(prior) = buf.request_hashes.get(&req.request_id) {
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
            }) = buf.request_id_cache.get(&req.request_id)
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
    let ownership = transaction_endpoint_ownership(ctx, txn_id, source, target)?;
    let committed_has =
        ownership == [true; 2] && transaction_edge_exists(ctx, txn_id, source, kind, target)?;
    let created_at = now_unix_nanos();
    let buffered = BufferedUnlink {
        source,
        target,
        kind,
        request_id: req.request_id,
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
        buf.request_hashes.insert(req.request_id, request_hash);
        buf.request_id_cache.insert(
            req.request_id,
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

/// Project a writer fault into the wire error taxonomy. The writer's own
/// variants already carry the classification, so this forwards them intact.
fn map_writer_err(err: WriterError) -> OpError {
    OpError::ExecError(brain_planner::ExecError::WriterFailed(err))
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
