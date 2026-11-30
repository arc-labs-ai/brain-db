//! LINK / UNLINK handlers — submit Link / Unlink phases through the
//! unified writer; in-TXN ops buffer for later commit.

use crate::clock::now_unix_nanos;
use brain_core::{EdgeKind, EdgeKindRef, MemoryId, NodeRef, RequestId};
use brain_planner::{LinkOp, UnlinkOp, WriterError};
use brain_protocol::envelope::request::{EdgeKindWire, LinkRequest, UnlinkRequest};
use brain_protocol::envelope::response::{LinkResponse, UnlinkResponse};

use crate::context::OpsContext;
use crate::error::OpError;
use crate::handlers::writer_handle::real_writer_handle;
use crate::state::idempotency::{hash_link_request, hash_unlink_request};
use crate::txn::{BufferedLink, BufferedReplay, BufferedUnlink};
use crate::write::{Phase, PhaseAck, Write, WriteId};

pub async fn handle_link(req: LinkRequest, ctx: &OpsContext) -> Result<LinkResponse, OpError> {
    validate_weight(req.weight, EdgeKind::from(req.kind))?;
    validate_distinct_endpoints("LINK", req.source, req.target)?;

    if let Some(txn_id) = req.txn_id {
        return handle_link_in_txn(req, txn_id, ctx).await;
    }

    let source = MemoryId::from(req.source);
    let target = MemoryId::from(req.target);
    let kind = EdgeKind::from(req.kind);

    let real_writer = real_writer_handle(ctx)?;
    let write_id =
        WriteId::from_request(RequestId::from(req.request_id), ctx.executor.caller_space);
    let request_hash = hash_link_request(&LinkOp {
        request_id: RequestId::from(req.request_id),
        source,
        target,
        kind,
        weight: req.weight,
        space_id: ctx.executor.caller_space,
    });

    // Idempotency replay short-circuit + conflict detection.
    match real_writer.idempotency_lookup(
        ctx.executor.caller_namespace,
        ctx.executor.caller_space,
        write_id,
        Some(request_hash),
    ) {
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
                weight: req.weight,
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
    let (src_exists, tgt_exists, already_existed) = peek_link_state(ctx, source, target, kind)?;
    if !src_exists {
        return Err(OpError::NotFound {
            what: "memory",
            detail: format!("LINK source memory {} not found", source.raw()),
        });
    }
    if !tgt_exists {
        return Err(OpError::NotFound {
            what: "memory",
            detail: format!("LINK target memory {} not found", target.raw()),
        });
    }

    let created_at = now_unix_nanos();
    let phase = Phase::Link {
        from: NodeRef::Memory(source),
        to: NodeRef::Memory(target),
        kind: EdgeKindRef::Builtin(kind),
        weight: req.weight,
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
        weight: req.weight,
        created_at_unix_nanos: created_at,
        already_existed,
    })
}

/// Read MEMORIES_TABLE for source + target existence and EDGES_TABLE
/// for the (source, kind, target) tuple. Returns
/// `(src_exists, tgt_exists, already_existed)` in one rtxn. Failure
/// of any of these reads becomes `OpError::ExecError(MetadataReadFailed)`.
fn peek_link_state(
    ctx: &OpsContext,
    source: MemoryId,
    target: MemoryId,
    kind: EdgeKind,
) -> Result<(bool, bool, bool), OpError> {
    let rtxn = ctx.executor.tenant_store()?.read_txn().map_err(|e| {
        OpError::ExecError(brain_planner::ExecError::MetadataReadFailed(e.to_string()))
    })?;
    let mem_t = rtxn
        .open_table(brain_metadata::tables::memory::MEMORIES_TABLE)
        .map_err(|e| {
            OpError::ExecError(brain_planner::ExecError::MetadataReadFailed(e.to_string()))
        })?;
    // Tenant wall — an endpoint owned by another `(namespace, space)` reads
    // as absent to this caller, so a cross-tenant LINK produces the same
    // NotFound-shaped leniency as a genuinely missing id (no create, no
    // existence oracle over foreign ids). Mirrors the read paths; the apply
    // layer re-checks inside the write txn as the authoritative guard.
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
    let src_exists = owned(source);
    let tgt_exists = owned(target);
    drop(mem_t);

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
    let already_existed = edges_t.get(key.as_slice()).ok().flatten().is_some();

    Ok((src_exists, tgt_exists, already_existed))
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

    match real_writer.idempotency_lookup(
        ctx.executor.caller_namespace,
        ctx.executor.caller_space,
        write_id,
        Some(request_hash),
    ) {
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
    let removed =
        caller_owns_endpoints(ctx, source, target)? && peek_edge_exists(ctx, source, target, kind)?;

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

/// `true` when the caller's `(namespace, space)` owns the memory rows behind
/// both edge endpoints. An endpoint that is missing, or owned by another
/// tenant, answers `false` — the same answer, so a caller learns nothing
/// about ids outside its own scope. UNLINK uses this to decide whether the
/// edge is its to report on at all; the apply layer re-asks inside the write
/// txn as the authoritative guard.
fn caller_owns_endpoints(
    ctx: &OpsContext,
    source: MemoryId,
    target: MemoryId,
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
    let owned = |id: MemoryId| -> bool {
        mem_t
            .get(id.to_be_bytes())
            .ok()
            .flatten()
            .map(|g| g.value())
            .is_some_and(|m| caller.owns(m.namespace_id, m.space_id_bytes))
    };
    Ok(owned(source) && owned(target))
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
    Ok(edges_t.get(key.as_slice()).ok().flatten().is_some())
}

async fn handle_link_in_txn(
    req: LinkRequest,
    txn_id: [u8; 16],
    ctx: &OpsContext,
) -> Result<LinkResponse, OpError> {
    let _ = ctx
        .txn_store
        .validate_active(txn_id, ctx.caller_connection_id)?;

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

    // Replay check.
    let cached = ctx
        .txn_store
        .with_buffer(txn_id, ctx.caller_connection_id, |buf| {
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
        })?;
    if let Some(resp) = cached {
        return Ok(resp);
    }

    // Reject the 1001st op now — replay-cache hits still replay, but
    // a fresh LINK against a full buffer fails fast.
    ctx.txn_store
        .with_buffer(txn_id, ctx.caller_connection_id, |buf| {
            buf.check_capacity_for_push()
        })?;

    // Validate both endpoints (committed or pending in-buffer).
    let (src_committed, tgt_committed) = {
        let rtxn = ctx.executor.tenant_store()?.read_txn().map_err(|e| {
            OpError::ExecError(brain_planner::ExecError::MetadataReadFailed(e.to_string()))
        })?;
        let table = rtxn
            .open_table(brain_metadata::tables::memory::MEMORIES_TABLE)
            .map_err(|e| {
                OpError::ExecError(brain_planner::ExecError::MetadataReadFailed(e.to_string()))
            })?;
        // Scope the existence probe: a foreign-tenant id must read as absent,
        // not present, so this in-txn preview can't be used as a cross-tenant
        // existence oracle. (The link mutation is already walled at apply time
        // — apply/edge.rs checks both endpoints' space — this closes the probe.)
        let in_scope = |id: MemoryId| {
            table
                .get(id.to_be_bytes())
                .ok()
                .flatten()
                .map(|g| g.value())
                .is_some_and(|row| {
                    row.namespace_id == ctx.executor.caller_namespace.raw()
                        && row.space_id_bytes == <[u8; 16]>::from(ctx.executor.caller_space)
                })
        };
        (in_scope(source), in_scope(target))
    };
    let (src_pending, tgt_pending) =
        ctx.txn_store
            .with_buffer(txn_id, ctx.caller_connection_id, |buf| {
                let ids: std::collections::HashSet<MemoryId> =
                    buf.encodes.iter().map(|e| e.memory_id).collect();
                Ok((ids.contains(&source), ids.contains(&target)))
            })?;
    if !(src_committed || src_pending) {
        return Err(OpError::NotFound {
            what: "memory",
            detail: format!("LINK source memory {} not found", source.raw()),
        });
    }
    if !(tgt_committed || tgt_pending) {
        return Err(OpError::NotFound {
            what: "memory",
            detail: format!("LINK target memory {} not found", target.raw()),
        });
    }

    // Detect already_existed against committed edges + earlier-in-txn links.
    let already_existed = {
        let rtxn = ctx.executor.tenant_store()?.read_txn().map_err(|e| {
            OpError::ExecError(brain_planner::ExecError::MetadataReadFailed(e.to_string()))
        })?;
        let table = rtxn
            .open_table(brain_metadata::tables::edge::EDGES_TABLE)
            .map_err(|e| {
                OpError::ExecError(brain_planner::ExecError::MetadataReadFailed(e.to_string()))
            })?;
        let key = brain_metadata::tables::edge::EdgeKey {
            from: brain_core::NodeRef::Memory(source),
            kind: brain_core::EdgeKindRef::Builtin(kind),
            to: brain_core::NodeRef::Memory(target),
            disambiguator: brain_metadata::tables::edge::zero_disambiguator(),
        }
        .encode();
        let committed_has = table.get(key.as_slice()).ok().flatten().is_some();
        let key_triple = (source, kind, target);
        let pending_has = ctx
            .txn_store
            .with_buffer(txn_id, ctx.caller_connection_id, |buf| {
                Ok(buf
                    .links
                    .iter()
                    .any(|l| (l.source, l.kind, l.target) == key_triple)
                    || buf.encodes.iter().any(|e| {
                        e.memory_id == source
                            && e.edges
                                .iter()
                                .any(|edge| edge.target == target && edge.kind == kind)
                    }))
            })
            .unwrap_or(false);
        // Also consider pending unlinks — if the canonical triple is
        // queued for removal, the next LINK is treated as a fresh
        // create (not an overwrite) unless the unlink is removed.
        let pending_unlinked = ctx
            .txn_store
            .with_buffer(txn_id, ctx.caller_connection_id, |buf| {
                Ok(buf.unlinked_edges.contains(&key_triple))
            })
            .unwrap_or(false);
        (committed_has || pending_has) && !pending_unlinked
    };

    let created_at = now_unix_nanos();
    let buffered = BufferedLink {
        source,
        target,
        kind,
        weight: req.weight,
        request_id: req.request_id,
        request_hash,
        created_at_unix_nanos: created_at,
        space_id: ctx.executor.caller_space,
    };
    ctx.txn_store
        .with_buffer(txn_id, ctx.caller_connection_id, |buf| {
            buf.links.push(buffered);
            // If this LINK undoes a pending UNLINK, drop the unlink mark.
            buf.unlinked_edges.remove(&(source, kind, target));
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
            Ok(())
        })?;

    Ok(LinkResponse {
        source: source.into(),
        target: target.into(),
        kind: EdgeKindWire::from(kind),
        weight: req.weight,
        created_at_unix_nanos: created_at,
        already_existed,
    })
}

async fn handle_unlink_in_txn(
    req: UnlinkRequest,
    txn_id: [u8; 16],
    ctx: &OpsContext,
) -> Result<UnlinkResponse, OpError> {
    let _ = ctx
        .txn_store
        .validate_active(txn_id, ctx.caller_connection_id)?;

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

    let cached = ctx
        .txn_store
        .with_buffer(txn_id, ctx.caller_connection_id, |buf| {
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
    ctx.txn_store
        .with_buffer(txn_id, ctx.caller_connection_id, |buf| {
            buf.check_capacity_for_push()
        })?;

    // Decide `removed` at preview time. An edge "exists" if it's in
    // the committed `edges_out` table OR appears in any pending
    // LINK in the buffer (including inline encode-edges), and isn't
    // already queued for unlink. A committed edge counts only when the
    // caller owns both endpoints, so the preview answers for a foreign
    // edge exactly as it answers for an absent one.
    let key_triple = (source, kind, target);
    let committed_has = caller_owns_endpoints(ctx, source, target)? && {
        let rtxn = ctx.executor.tenant_store()?.read_txn().map_err(|e| {
            OpError::ExecError(brain_planner::ExecError::MetadataReadFailed(e.to_string()))
        })?;
        let table = rtxn
            .open_table(brain_metadata::tables::edge::EDGES_TABLE)
            .map_err(|e| {
                OpError::ExecError(brain_planner::ExecError::MetadataReadFailed(e.to_string()))
            })?;
        let key = brain_metadata::tables::edge::EdgeKey {
            from: brain_core::NodeRef::Memory(source),
            kind: brain_core::EdgeKindRef::Builtin(kind),
            to: brain_core::NodeRef::Memory(target),
            disambiguator: brain_metadata::tables::edge::zero_disambiguator(),
        }
        .encode();
        table.get(key.as_slice()).ok().flatten().is_some()
    };
    let pending_has = ctx
        .txn_store
        .with_buffer(txn_id, ctx.caller_connection_id, |buf| {
            Ok(buf
                .links
                .iter()
                .any(|l| (l.source, l.kind, l.target) == key_triple)
                || buf.encodes.iter().any(|e| {
                    e.memory_id == source
                        && e.edges
                            .iter()
                            .any(|edge| edge.target == target && edge.kind == kind)
                }))
        })?;
    let already_unlinked = ctx
        .txn_store
        .with_buffer(txn_id, ctx.caller_connection_id, |buf| {
            Ok(buf.unlinked_edges.contains(&key_triple))
        })?;

    let removed = (committed_has || pending_has) && !already_unlinked;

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
    ctx.txn_store
        .with_buffer(txn_id, ctx.caller_connection_id, |buf| {
            buf.unlinks.push(buffered);
            if removed {
                buf.unlinked_edges.insert(key_triple);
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
            Ok(())
        })?;

    Ok(UnlinkResponse {
        source: source.into(),
        target: target.into(),
        kind: EdgeKindWire::from(kind),
        removed,
    })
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

fn validate_weight(weight: f32, kind: EdgeKind) -> Result<(), OpError> {
    let (lo, hi) = if matches!(kind, EdgeKind::Contradicts) {
        (-1.0_f32, 1.0_f32)
    } else {
        (0.0_f32, 1.0_f32)
    };
    if !(lo..=hi).contains(&weight) || weight.is_nan() {
        return Err(OpError::InvalidRequest(format!(
            "LINK weight {weight} out of range [{lo}, {hi}] for kind {kind:?}"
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

    #[test]
    fn distinct_endpoints_are_accepted() {
        validate_distinct_endpoints("LINK", 1, 2).expect("distinct ids are an edge");
        validate_distinct_endpoints("UNLINK", 2, 1).expect("direction does not matter here");
    }
}
