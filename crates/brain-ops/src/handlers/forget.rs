//! FORGET handler — non-TXN path submits a Tombstone phase through
//! the unified writer; in-TXN ops buffer for later commit.

use crate::clock::now_unix_nanos;
use std::collections::HashSet;
use std::sync::Arc;

use brain_core::{EdgeKind, MemoryId};
use brain_metadata::tables::edge::{list_memory_edges_from, list_memory_edges_to};
use brain_metadata::tables::memory::{flags, MEMORIES_TABLE};
use brain_planner::executor::{
    ResidentMemoryLifecycle, ResidentMemorySnapshot, ResidentSpaceRead, ResidentSpaceRecordsError,
    ResidentSpaceUse,
};
use brain_planner::{plan_forget_inner, ForgetOp, ForgetOutcome};
use brain_protocol::envelope::request::{ForgetMode, ForgetRequest};
use brain_protocol::envelope::response::ForgetResponse;
use redb::ReadableTable;

use crate::context::OpsContext;
use crate::error::OpError;
use crate::handlers::hype_vectors::delete_hype_vectors;
use crate::handlers::writer_handle::real_writer_handle;
use crate::index::text_indexer::LexicalChange;
use crate::state::idempotency::hash_forget_request;
use crate::txn::{BufferedForget, ForgetOverlayRevision, TxnBuffer};
use crate::write::phase::TombstoneMode as PhaseTombstoneMode;
use crate::write::{Phase, PhaseAck, TombstoneTarget, Write, WriteId};

pub async fn handle_forget(
    req: ForgetRequest,
    ctx: &OpsContext,
) -> Result<ForgetResponse, OpError> {
    if let Some(txn_id) = req.txn_id {
        return handle_forget_in_txn(req, txn_id, ctx).await;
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
                ctx.lexical
                    .publish(
                        LexicalChange::MemoryForgotten {
                            id: memory_id,
                            space: ctx.executor.caller_space,
                            hard: matches!(req.mode, ForgetMode::Hard),
                        },
                        None,
                    )
                    .await;
                cleanup_search_aids(ctx, memory_id).await;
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
        cleanup_search_aids(ctx, memory_id).await;
    }

    Ok(ForgetResponse {
        memory_id: memory_id_wire,
        was_already_forgotten,
        edges_removed,
    })
}

/// Retire the forgotten memory's HyPE question vectors. Its lexical document
/// is removed by the writer that committed the tombstone.
async fn cleanup_search_aids(ctx: &OpsContext, memory_id: MemoryId) {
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

impl From<ResidentMemoryLifecycle> for ForgetLifecycle {
    fn from(state: ResidentMemoryLifecycle) -> Self {
        match state {
            ResidentMemoryLifecycle::Missing => Self::Missing,
            ResidentMemoryLifecycle::Active => Self::Active,
            ResidentMemoryLifecycle::SoftForgotten => Self::SoftForgotten,
            ResidentMemoryLifecycle::HardForgotten => Self::HardForgotten,
        }
    }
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

type DirectedEdge = (MemoryId, EdgeKind, MemoryId);

/// The committed rows of one exact generation that FORGET, LINK and UNLINK
/// validation reads: a memory's lifecycle, whether an edge exists, and one
/// snapshot around a memory and its incident edges. Each call reads its own
/// snapshot of the generation; none writes.
pub trait GenerationRows {
    fn memory_lifecycle(
        &self,
        id: MemoryId,
    ) -> Result<ResidentMemoryLifecycle, ResidentSpaceRecordsError>;

    fn memory_edge_exists(
        &self,
        source: MemoryId,
        kind: EdgeKind,
        target: MemoryId,
    ) -> Result<bool, ResidentSpaceRecordsError>;

    fn with_memory_snapshot<T, E>(
        &self,
        anchor: MemoryId,
        map_error: impl Fn(ResidentSpaceRecordsError) -> E,
        read: impl FnOnce(ResidentMemorySnapshot<'_>) -> Result<T, E>,
    ) -> Result<T, E>;
}

/// A transaction's or a request's read permit on the generation.
impl GenerationRows for ResidentSpaceRead {
    fn memory_lifecycle(
        &self,
        id: MemoryId,
    ) -> Result<ResidentMemoryLifecycle, ResidentSpaceRecordsError> {
        ResidentSpaceRead::memory_lifecycle(self, id)
    }

    fn memory_edge_exists(
        &self,
        source: MemoryId,
        kind: EdgeKind,
        target: MemoryId,
    ) -> Result<bool, ResidentSpaceRecordsError> {
        ResidentSpaceRead::memory_edge_exists(self, source, kind, target)
    }

    fn with_memory_snapshot<T, E>(
        &self,
        anchor: MemoryId,
        map_error: impl Fn(ResidentSpaceRecordsError) -> E,
        read: impl FnOnce(ResidentMemorySnapshot<'_>) -> Result<T, E>,
    ) -> Result<T, E> {
        ResidentSpaceRead::with_memory_snapshot(self, anchor, map_error, read)
    }
}

/// The space writer's own use of the generation, validating the write it
/// stages.
impl GenerationRows for ResidentSpaceUse {
    fn memory_lifecycle(
        &self,
        id: MemoryId,
    ) -> Result<ResidentMemoryLifecycle, ResidentSpaceRecordsError> {
        ResidentSpaceUse::memory_lifecycle(self, id)
    }

    fn memory_edge_exists(
        &self,
        source: MemoryId,
        kind: EdgeKind,
        target: MemoryId,
    ) -> Result<bool, ResidentSpaceRecordsError> {
        ResidentSpaceUse::memory_edge_exists(self, source, kind, target)
    }

    fn with_memory_snapshot<T, E>(
        &self,
        anchor: MemoryId,
        map_error: impl Fn(ResidentSpaceRecordsError) -> E,
        read: impl FnOnce(ResidentMemorySnapshot<'_>) -> Result<T, E>,
    ) -> Result<T, E> {
        ResidentSpaceUse::with_memory_snapshot(self, anchor, map_error, read)
    }
}

struct ForgetOverlay {
    mode: Option<ForgetMode>,
    tombstoned: HashSet<MemoryId>,
    encoded: HashSet<MemoryId>,
    linked: HashSet<DirectedEdge>,
    unlinked: HashSet<DirectedEdge>,
}

impl ForgetOverlay {
    fn capture(buffer: &TxnBuffer, id: MemoryId) -> Self {
        Self {
            mode: buffered_forget_mode(buffer, id),
            tombstoned: buffer.tombstoned.clone(),
            encoded: buffer
                .encodes
                .iter()
                .map(|encode| encode.memory_id)
                .collect(),
            linked: buffer.linked_edges_at(id),
            unlinked: buffer.unlinked_edges_at(id),
        }
    }

    fn preview(
        mut self,
        reader: &impl GenerationRows,
        id: MemoryId,
        mode: ForgetMode,
        checkpoint: impl FnMut() -> Result<(), OpError>,
    ) -> Result<(ForgetOutcome, u32), OpError> {
        reader.with_memory_snapshot(id, metadata_read_failed, |snapshot| {
            let committed = ForgetLifecycle::from(snapshot.anchor_lifecycle());
            let lifecycle = overlay_lifecycle(committed, self.mode, self.encoded.contains(&id));
            let outcome = lifecycle.outcome(mode);
            let mut count = 0u32;
            if !matches!(lifecycle, ForgetLifecycle::Active) {
                return Ok((outcome, count));
            }
            let peer_of = |source, target| if source == id { target } else { source };
            snapshot.visit_live_incident_edges(
                metadata_read_failed,
                checkpoint,
                |source, kind, target| {
                    if !self.tombstoned.contains(&peer_of(source, target))
                        && !self.unlinked.contains(&(source, kind, target))
                    {
                        self.linked.remove(&(source, kind, target));
                        count = count.saturating_add(1);
                    }
                },
            )?;
            for (source, _, target) in self.linked {
                let peer = peer_of(source, target);
                if !self.tombstoned.contains(&peer)
                    && (peer == id
                        || self.encoded.contains(&peer)
                        || matches!(
                            snapshot.lifecycle(peer).map_err(metadata_read_failed)?,
                            ResidentMemoryLifecycle::Active
                        ))
                {
                    count = count.saturating_add(1);
                }
            }
            Ok((outcome, count))
        })
    }
}

/// The outcome of forgetting `id` in one exact generation outside a
/// transaction, and the live memory-to-memory edges the tombstone hides.
pub fn exact_forget_outcome(
    reader: &impl GenerationRows,
    id: MemoryId,
    mode: ForgetMode,
) -> Result<(ForgetOutcome, u32), OpError> {
    ForgetOverlay {
        mode: None,
        tombstoned: HashSet::new(),
        encoded: HashSet::new(),
        linked: HashSet::new(),
        unlinked: HashSet::new(),
    }
    .preview(reader, id, mode, || Ok(()))
}

fn buffered_forget_mode(buffer: &TxnBuffer, id: MemoryId) -> Option<ForgetMode> {
    buffer.tombstoned.contains(&id).then(|| {
        buffer
            .forgets
            .iter()
            .rfind(|forget| forget.memory_id == id)
            .map_or(ForgetMode::Soft, |forget| forget.mode)
    })
}

fn overlay_lifecycle(
    committed: ForgetLifecycle,
    buffered_mode: Option<ForgetMode>,
    buffered_encode: bool,
) -> ForgetLifecycle {
    match (committed, buffered_mode, buffered_encode) {
        (ForgetLifecycle::HardForgotten, _, _) | (_, Some(ForgetMode::Hard), _) => {
            ForgetLifecycle::HardForgotten
        }
        (_, Some(ForgetMode::Soft), _) => ForgetLifecycle::SoftForgotten,
        (ForgetLifecycle::Missing, None, true) => ForgetLifecycle::Active,
        _ => committed,
    }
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

async fn handle_forget_in_txn(
    req: ForgetRequest,
    txn_id: [u8; 16],
    ctx: &OpsContext,
) -> Result<ForgetResponse, OpError> {
    plan_forget_inner(&req, &ctx.planner_ctx)?;
    let memory_id = MemoryId::from(req.memory_id);
    let space_id = ctx.executor.caller_space;
    let request_hash = hash_forget_request(&ForgetOp {
        request_id: brain_core::RequestId::from(req.request_id),
        memory_id,
        mode: req.mode,
        space_id,
    });
    let forget = BufferedForget {
        memory_id,
        mode: req.mode,
        request_id: req.request_id,
        request_hash,
        created_at_unix_nanos: now_unix_nanos(),
        space_id,
    };

    let cached = ctx.with_transaction_buffer(txn_id, |buf| {
        let cached = buf.replay_forget(req.request_id, request_hash)?;
        if cached.is_none() {
            buf.check_capacity_for_push()?;
        }
        Ok(cached)
    })?;
    if let Some(response) = cached {
        return Ok(response);
    }

    match ctx.transaction_space_reader(txn_id)? {
        Some(reader) => preview_scoped_forget(ctx, txn_id, reader, forget).await,
        None => preview_legacy_forget(ctx, txn_id, forget),
    }
}

enum ScopedForgetPreview {
    Replay(ForgetResponse),
    Scan(ForgetOverlayRevision, ForgetOverlay),
}

async fn preview_scoped_forget(
    ctx: &OpsContext,
    txn_id: [u8; 16],
    reader: &ResidentSpaceRead,
    mut forget: BufferedForget,
) -> Result<ForgetResponse, OpError> {
    let authority = ctx.transaction_authority().ok_or(OpError::TxnNotFound)?;
    let store = &ctx.txn_store;
    let deadline = store.scoped_preview_deadline(txn_id, authority)?;
    loop {
        let (revision, overlay) = match store.with_scoped_buffer(txn_id, authority, |buffer| {
            store.check_preview_deadline(deadline)?;
            if let Some(response) = buffer.replay_forget(forget.request_id, forget.request_hash)? {
                return Ok(ScopedForgetPreview::Replay(response));
            }
            buffer.check_capacity_for_push()?;
            Ok(ScopedForgetPreview::Scan(
                buffer.forget_overlay_revision(),
                ForgetOverlay::capture(buffer, forget.memory_id),
            ))
        })? {
            ScopedForgetPreview::Replay(response) => return Ok(response),
            ScopedForgetPreview::Scan(revision, overlay) => (revision, overlay),
        };
        let owner = reader.clone();
        let worker_store = Arc::clone(store);
        let span = tracing::Span::current();
        let preview = glommio::executor()
            .spawn_blocking(move || {
                span.in_scope(|| {
                    let checkpoint = || worker_store.check_preview_deadline(deadline);
                    checkpoint()?;
                    overlay.preview(&owner, forget.memory_id, forget.mode, checkpoint)
                })
            })
            .await;
        if matches!(&preview, Err(OpError::TxnExpired)) {
            return Err(OpError::TxnExpired);
        }

        if let Some(response) = store.with_scoped_buffer(txn_id, authority, |buffer| {
            store.check_preview_deadline(deadline)?;
            forget.created_at_unix_nanos = now_unix_nanos();
            buffer.record_forget_if_current(&revision, forget, preview)
        })? {
            return Ok(response);
        }
    }
}

fn preview_legacy_forget(
    ctx: &OpsContext,
    txn_id: [u8; 16],
    mut forget: BufferedForget,
) -> Result<ForgetResponse, OpError> {
    let store = ctx.executor.tenant_store()?;
    let rtxn = store.read_txn().map_err(metadata_read_failed)?;
    let committed = lifecycle(&rtxn, ctx, forget.memory_id)?;
    ctx.with_transaction_buffer(txn_id, |buf| {
        if let Some(response) = buf.replay_forget(forget.request_id, forget.request_hash)? {
            return Ok(response);
        }
        buf.check_capacity_for_push()?;
        let memory_id = forget.memory_id;
        let lifecycle = overlay_lifecycle(
            committed,
            buffered_forget_mode(buf, memory_id),
            buf.encodes
                .iter()
                .any(|encode| encode.memory_id == memory_id),
        );
        let outcome = lifecycle.outcome(forget.mode);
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
        forget.created_at_unix_nanos = now_unix_nanos();
        Ok(buf.record_forget(forget, outcome, edges_removed))
    })
}

#[cfg(test)]
mod tests {
    use brain_core::MemoryId;
    use brain_planner::ForgetOutcome;
    use brain_protocol::envelope::request::ForgetMode;

    use super::exact_forget_outcome;
    use crate::handlers::recall::tests::recall_test_resident_holding;

    /// A read permit on the generation decides FORGET from the generation's
    /// own rows: a live memory is tombstoned, an unknown one is not found.
    #[test]
    fn a_read_permit_decides_forget_from_the_generation() {
        let (_root, _resident, reader) = recall_test_resident_holding(1);
        let live = MemoryId::pack(7, 1, 1);
        let unknown = MemoryId::pack(7, 2, 1);
        assert!(matches!(
            exact_forget_outcome(&reader, live, ForgetMode::Soft).unwrap(),
            (ForgetOutcome::Tombstoned, 0)
        ));
        assert!(matches!(
            exact_forget_outcome(&reader, unknown, ForgetMode::Soft).unwrap(),
            (ForgetOutcome::MemoryNotFound, 0)
        ));
    }
}
