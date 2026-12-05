//! FORGET handler — non-TXN path submits a Tombstone phase through
//! the unified writer; in-TXN ops buffer for later commit.

use crate::clock::now_unix_nanos;
use brain_core::MemoryId;
use brain_metadata::tables::edge::{list_memory_edges_from, list_memory_edges_to};
use brain_metadata::tables::memory::{flags, MEMORIES_TABLE};
use brain_planner::{plan_forget_inner, ForgetOp, ForgetOutcome};
use brain_protocol::envelope::request::{ForgetMode, ForgetRequest};
use brain_protocol::envelope::response::ForgetResponse;

use crate::context::OpsContext;
use crate::error::OpError;
use crate::handlers::hype_vectors::delete_hype_vectors;
use crate::handlers::writer_handle::real_writer_handle;
use crate::index::text_indexer::MemoryTextOp;
use crate::state::idempotency::hash_forget_request;
use crate::txn::{BufferedForget, TxnBuffer};
use crate::write::phase::TombstoneMode as PhaseTombstoneMode;
use crate::write::{Phase, PhaseAck, TombstoneTarget, Write, WriteId};

pub async fn handle_forget(
    req: ForgetRequest,
    ctx: &OpsContext,
) -> Result<ForgetResponse, OpError> {
    if let Some(txn_id) = req.txn_id {
        return handle_forget_in_txn(req, txn_id, ctx);
    }

    let memory_id_wire = req.memory_id;
    // Validate input (mode range etc.) via the existing planner check.
    let _ = plan_forget_inner(&req, &ctx.planner_ctx)?;

    let memory_id = MemoryId::from(memory_id_wire);
    let real_writer = real_writer_handle(ctx)?;
    let write_id = WriteId::from_request(
        brain_core::RequestId::from(req.request_id),
        ctx.executor.caller_space,
    );
    let request_hash = hash_forget_request(&ForgetOp {
        request_id: brain_core::RequestId::from(req.request_id),
        memory_id,
        mode: req.mode,
        space_id: ctx.executor.caller_space,
    });

    // Idempotency: a true replay (same hash) returns the cached
    // outcome; a mismatched hash on the same WriteId is a conflict.
    match real_writer.idempotency_lookup(write_id, Some(request_hash)) {
        crate::writer::submit::CacheLookup::Hit(_cached) => {
            // A replay can finish cleanup while the memory is still tombstoned.
            if matches!(
                read_lifecycle(ctx, memory_id),
                Ok(ForgetLifecycle::SoftForgotten | ForgetLifecycle::HardForgotten)
            ) {
                cleanup_search_aids(ctx, memory_id, req.mode).await;
            }
            return Ok(ForgetResponse {
                memory_id: memory_id_wire,
                was_already_forgotten: false,
                edges_removed: 0,
            });
        }
        crate::writer::submit::CacheLookup::Conflict => {
            return Err(OpError::ExecError(brain_planner::ExecError::WriterFailed(
                brain_planner::WriterError::Conflict(format!(
                    "forget request_id replay with different params: request_id={}",
                    hex_short(&req.request_id),
                )),
            )));
        }
        crate::writer::submit::CacheLookup::Miss => {}
    }

    let (outcome, edges_removed) = {
        let store = ctx.executor.tenant_store()?;
        let rtxn = store.read_txn().map_err(metadata_read_failed)?;
        let lifecycle = lifecycle(&rtxn, ctx, memory_id)?;
        let outcome = lifecycle.outcome(req.mode);
        let edges_removed = if matches!(lifecycle, ForgetLifecycle::Active) {
            count_live_edges(&rtxn, memory_id, EdgeView::Committed)?
        } else {
            0
        };
        (outcome, edges_removed)
    };
    let was_already_forgotten = !matches!(outcome, ForgetOutcome::Tombstoned);

    if !was_already_forgotten {
        let phase = Phase::Tombstone {
            target: TombstoneTarget::Memory {
                id: memory_id,
                mode: map_mode(req.mode),
            },
            reason: 1, // ClientRequest
            at_unix_nanos: now_unix_nanos(),
        };
        let write = Write::single(write_id, ctx.executor.caller_space, phase)
            .with_namespace(ctx.executor.caller_namespace)
            .with_request_hash(request_hash);
        let ack = real_writer
            .submit(write)
            .await
            .map_err(|e| OpError::ExecError(brain_planner::ExecError::WriterFailed(e)))?;
        debug_assert!(matches!(ack.single_phase(), PhaseAck::Tombstoned { .. }));
        cleanup_search_aids(ctx, memory_id, req.mode).await;
    }

    Ok(ForgetResponse {
        memory_id: memory_id_wire,
        was_already_forgotten,
        edges_removed,
    })
}

async fn cleanup_search_aids(ctx: &OpsContext, memory_id: MemoryId, mode: ForgetMode) {
    if let Some(dispatcher) = ctx.memory_text_dispatcher.as_ref() {
        dispatcher
            .dispatch(MemoryTextOp::Forget {
                id: memory_id,
                hard: matches!(mode, ForgetMode::Hard),
            })
            .await;
    }

    let _ = delete_hype_vectors(ctx, ctx.executor.caller_namespace, memory_id).await;
}

fn hex_short(bytes: &[u8; 16]) -> String {
    let mut s = String::with_capacity(8);
    for b in &bytes[..4] {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

#[derive(Clone, Copy)]
enum ForgetLifecycle {
    Missing,
    Active,
    SoftForgotten,
    HardForgotten,
}

impl ForgetLifecycle {
    fn outcome(self, mode: ForgetMode) -> ForgetOutcome {
        match (self, mode) {
            (Self::Active, _) | (Self::SoftForgotten, ForgetMode::Hard) => {
                ForgetOutcome::Tombstoned
            }
            (Self::SoftForgotten, ForgetMode::Soft) | (Self::HardForgotten, _) => {
                ForgetOutcome::AlreadyTombstoned
            }
            (Self::Missing, _) => ForgetOutcome::MemoryNotFound,
        }
    }
}

fn read_lifecycle(ctx: &OpsContext, id: MemoryId) -> Result<ForgetLifecycle, OpError> {
    let store = ctx.executor.tenant_store()?;
    let rtxn = store.read_txn().map_err(metadata_read_failed)?;
    lifecycle(&rtxn, ctx, id)
}

fn metadata_read_failed(error: impl std::fmt::Display) -> OpError {
    OpError::ExecError(brain_planner::ExecError::MetadataReadFailed(
        error.to_string(),
    ))
}

enum EdgeView<'a> {
    Committed,
    CommittedAndBuffer(&'a TxnBuffer),
    Buffer(&'a TxnBuffer),
}

/// Count memory-to-memory edges in the snapshot at the Forget request,
/// including earlier writes in the same transaction.
fn count_live_edges(
    rtxn: &redb::ReadTransaction,
    id: MemoryId,
    view: EdgeView<'_>,
) -> Result<u32, OpError> {
    let memories = rtxn
        .open_table(MEMORIES_TABLE)
        .map_err(metadata_read_failed)?;
    let buffer = match view {
        EdgeView::Committed => None,
        EdgeView::CommittedAndBuffer(buf) | EdgeView::Buffer(buf) => Some(buf),
    };
    let mut pending = buffer.map(|buf| buf.linked_edges_at(id));
    let mut count = 0u32;
    if matches!(view, EdgeView::Committed | EdgeView::CommittedAndBuffer(_)) {
        for incoming in [false, true] {
            let page = if incoming {
                list_memory_edges_to(rtxn, id, None, 0)
            } else {
                list_memory_edges_from(rtxn, id, None, 0)
            }
            .map_err(metadata_read_failed)?;
            for (kind, peer, _) in page.rows {
                if (incoming && peer == id)
                    || buffer.is_some_and(|buf| buf.tombstoned.contains(&peer))
                {
                    continue;
                }
                let (source, target) = if incoming { (peer, id) } else { (id, peer) };
                if buffer.is_some_and(|buf| buf.edge_is_unlinked(source, kind, target)) {
                    continue;
                }
                if memories
                    .get(peer.to_be_bytes())
                    .map_err(metadata_read_failed)?
                    .is_some_and(|row| row.value().is_active())
                {
                    if let Some(pending) = &mut pending {
                        pending.remove(&(source, kind, target));
                    }
                    count = count.saturating_add(1);
                }
            }
        }
    }
    if let (Some(buf), Some(pending)) = (buffer, pending.filter(|edges| !edges.is_empty())) {
        let encoded: std::collections::HashSet<_> =
            buf.encodes.iter().map(|encode| encode.memory_id).collect();
        for (source, _, target) in pending {
            let peer = if source == id { target } else { source };
            if buf.tombstoned.contains(&peer) {
                continue;
            }
            if peer == id
                || encoded.contains(&peer)
                || memories
                    .get(peer.to_be_bytes())
                    .map_err(metadata_read_failed)?
                    .is_some_and(|row| row.value().is_active())
            {
                count = count.saturating_add(1);
            }
        }
    }
    Ok(count)
}

fn lifecycle(
    rtxn: &redb::ReadTransaction,
    ctx: &OpsContext,
    id: MemoryId,
) -> Result<ForgetLifecycle, OpError> {
    let table = rtxn
        .open_table(MEMORIES_TABLE)
        .map_err(metadata_read_failed)?;
    let Some(guard) = table.get(id.to_be_bytes()).map_err(metadata_read_failed)? else {
        return Ok(ForgetLifecycle::Missing);
    };
    let row = guard.value();
    // Foreign memories are indistinguishable from missing memories.
    if !brain_metadata::RowScope::new(ctx.executor.caller_namespace, ctx.executor.caller_space)
        .owns(row.namespace_id, row.space_id_bytes)
    {
        return Ok(ForgetLifecycle::Missing);
    }
    Ok(if row.flags & flags::HARD_FORGOTTEN != 0 {
        ForgetLifecycle::HardForgotten
    } else if row.is_active() {
        ForgetLifecycle::Active
    } else {
        ForgetLifecycle::SoftForgotten
    })
}

fn map_mode(mode: ForgetMode) -> PhaseTombstoneMode {
    match mode {
        ForgetMode::Soft => PhaseTombstoneMode::Soft,
        ForgetMode::Hard => PhaseTombstoneMode::Hard,
    }
}

fn handle_forget_in_txn(
    req: ForgetRequest,
    txn_id: [u8; 16],
    ctx: &OpsContext,
) -> Result<ForgetResponse, OpError> {
    plan_forget_inner(&req, &ctx.planner_ctx)?;

    let memory_id = MemoryId::from(req.memory_id);
    let request_hash = hash_forget_request(&ForgetOp {
        request_id: brain_core::RequestId::from(req.request_id),
        memory_id,
        mode: req.mode,
        space_id: ctx.executor.caller_space,
    });

    let cached = ctx
        .txn_store
        .with_buffer(txn_id, ctx.caller_connection_id, |buf| {
            let cached = buf.replay_forget(req.request_id, request_hash)?;
            if cached.is_none() {
                buf.check_capacity_for_push()?;
            }
            Ok(cached)
        })?;
    if let Some(response) = cached {
        return Ok(response);
    }

    let store = ctx.executor.tenant_store()?;
    let rtxn = store.read_txn().map_err(metadata_read_failed)?;
    let committed = lifecycle(&rtxn, ctx, memory_id)?;

    ctx.txn_store
        .with_buffer(txn_id, ctx.caller_connection_id, |buf| {
            if let Some(response) = buf.replay_forget(req.request_id, request_hash)? {
                return Ok(response);
            }
            buf.check_capacity_for_push()?;
            let lifecycle = if matches!(committed, ForgetLifecycle::HardForgotten) {
                committed
            } else if buf.tombstoned.contains(&memory_id) {
                match buf
                    .forgets
                    .iter()
                    .rfind(|forget| forget.memory_id == memory_id)
                {
                    Some(forget) if matches!(forget.mode, ForgetMode::Hard) => {
                        ForgetLifecycle::HardForgotten
                    }
                    _ => ForgetLifecycle::SoftForgotten,
                }
            } else if matches!(committed, ForgetLifecycle::Missing)
                && buf
                    .encodes
                    .iter()
                    .any(|encode| encode.memory_id == memory_id)
            {
                ForgetLifecycle::Active
            } else {
                committed
            };
            let outcome = lifecycle.outcome(req.mode);
            let edges_removed = if matches!(lifecycle, ForgetLifecycle::Active) {
                let view = if matches!(committed, ForgetLifecycle::Active) {
                    EdgeView::CommittedAndBuffer(buf)
                } else {
                    EdgeView::Buffer(buf)
                };
                count_live_edges(&rtxn, memory_id, view)?
            } else {
                0
            };
            Ok(buf.record_forget(
                BufferedForget {
                    memory_id,
                    mode: req.mode,
                    request_id: req.request_id,
                    request_hash,
                    created_at_unix_nanos: now_unix_nanos(),
                    space_id: ctx.executor.caller_space,
                },
                outcome,
                edges_removed,
            ))
        })
}
