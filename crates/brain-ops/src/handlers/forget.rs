//! FORGET previews use the exact generation. Transactional writes buffer for commit.

use crate::clock::now_unix_nanos;
use std::collections::HashSet;
use std::sync::Arc;

use brain_core::{EdgeKind, MemoryId};
use brain_metadata::cascade::ForgetGrace;
use brain_metadata::tables::memory::{flags, restore_deadline, MemoryMetadata, MEMORIES_TABLE};
use brain_planner::executor::{
    ResidentMemoryLifecycle, ResidentMemorySnapshot, ResidentSpaceRead, ResidentSpaceRecordsError,
};
use brain_planner::{plan_forget_inner, ForgetOp, ForgetOutcome};
use brain_protocol::envelope::request::{ForgetMode, ForgetRequest};
use brain_protocol::envelope::response::ForgetResponse;
use redb::ReadableTable;

use crate::context::OpsContext;
use crate::error::OpError;
use crate::state::idempotency::hash_forget_request;
use crate::txn::{BufferedForget, ForgetOverlayRevision, TxnBuffer};

/// The restore deadline of a committed soft tombstone.
pub fn committed_restore_until(row: &MemoryMetadata, grace: ForgetGrace) -> Option<u64> {
    if row.is_active() || row.flags & flags::HARD_FORGOTTEN != 0 {
        return None;
    }
    row.tombstoned_at_unix_nanos
        .map(|at| restore_deadline(at, grace.as_nanos()))
}

/// The remaining restore window for a committed forget in this generation.
pub fn stored_restore_until(
    reader: &ResidentSpaceRead,
    id: MemoryId,
    grace: ForgetGrace,
    now: u64,
) -> Result<Option<u64>, OpError> {
    reader.with_scoped_snapshot(forget_read_failed, |txn, scope| {
        let table = txn
            .open_table(MEMORIES_TABLE)
            .map_err(metadata_read_failed)?;
        let Some(stored) = table.get(id.to_be_bytes()).map_err(metadata_read_failed)? else {
            return Ok(None);
        };
        let row = stored.value();
        if row.memory_id() != id {
            return Err(forget_read_failed(
                ResidentSpaceRecordsError::MemoryKeyMismatch,
            ));
        }
        if row.namespace() != scope.namespace() || row.space_id() != scope.space() {
            return Err(forget_read_failed(
                ResidentSpaceRecordsError::MemoryOwnerMismatch,
            ));
        }
        Ok(committed_restore_until(&row, grace).filter(|&deadline| now < deadline))
    })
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

fn metadata_read_failed(error: impl std::fmt::Display) -> OpError {
    OpError::ExecError(brain_planner::ExecError::MetadataReadFailed(
        error.to_string(),
    ))
}

fn forget_read_failed(error: ResidentSpaceRecordsError) -> OpError {
    match error {
        ResidentSpaceRecordsError::MemoryKeyMismatch
        | ResidentSpaceRecordsError::MemoryOwnerMismatch => OpError::RecallRecords(error),
        other => metadata_read_failed(other),
    }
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

    fn preview_transactional(
        self,
        reader: &ResidentSpaceRead,
        forget: &BufferedForget,
        grace: ForgetGrace,
        mut checkpoint: impl FnMut() -> Result<(), OpError>,
        now: impl FnOnce() -> u64,
    ) -> Result<(ForgetOutcome, u32, Option<u64>), OpError> {
        checkpoint()?;
        let needs_committed_row = self.mode.is_none() && forget.mode == ForgetMode::Soft;
        let (outcome, edges) =
            self.preview(reader, forget.memory_id, forget.mode, &mut checkpoint)?;
        let restore_until = if needs_committed_row && outcome == ForgetOutcome::AlreadyTombstoned {
            checkpoint()?;
            stored_restore_until(reader, forget.memory_id, grace, now())?
        } else {
            None
        };
        Ok((outcome, edges, restore_until))
    }

    fn preview(
        mut self,
        reader: &impl GenerationRows,
        id: MemoryId,
        mode: ForgetMode,
        checkpoint: impl FnMut() -> Result<(), OpError>,
    ) -> Result<(ForgetOutcome, u32), OpError> {
        reader.with_memory_snapshot(id, forget_read_failed, |snapshot| {
            let committed = ForgetLifecycle::from(snapshot.anchor_lifecycle());
            let lifecycle = overlay_lifecycle(committed, self.mode, self.encoded.contains(&id));
            let outcome = lifecycle.outcome(mode);
            let mut count = 0u32;
            if !matches!(lifecycle, ForgetLifecycle::Active) {
                return Ok((outcome, count));
            }
            let peer_of = |source, target| if source == id { target } else { source };
            snapshot.visit_live_incident_edges(
                forget_read_failed,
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
                            snapshot.lifecycle(peer).map_err(forget_read_failed)?,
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

pub async fn handle_forget(
    req: ForgetRequest,
    request_id: [u8; 16],
    ctx: &OpsContext,
) -> Result<ForgetResponse, OpError> {
    let txn_id = req.txn_id.ok_or(OpError::TxnNotFound)?;
    let reader = ctx
        .transaction_space_reader(txn_id)?
        .ok_or(OpError::TxnNotFound)?;
    plan_forget_inner(&req, request_id.into(), &ctx.planner_ctx)?;
    let memory_id = MemoryId::from(req.memory_id);
    let space_id = ctx.executor.caller_space;
    let request_hash = hash_forget_request(&ForgetOp {
        request_id: brain_core::RequestId::from(request_id),
        memory_id,
        mode: req.mode,
        space_id,
    });
    let forget = BufferedForget {
        memory_id,
        mode: req.mode,
        request_id,
        request_hash,
        created_at_unix_nanos: now_unix_nanos(),
        space_id,
    };
    preview_scoped_forget(ctx, txn_id, reader, forget).await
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
    let forget_grace = ctx.executor.stores.shared().forget_grace();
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
                    overlay.preview_transactional(
                        &owner,
                        &forget,
                        forget_grace,
                        checkpoint,
                        now_unix_nanos,
                    )
                })
            })
            .await;
        if matches!(&preview, Err(OpError::TxnExpired)) {
            return Err(OpError::TxnExpired);
        }

        if let Some(response) = store.with_scoped_buffer(txn_id, authority, |buffer| {
            store.check_preview_deadline(deadline)?;
            forget.created_at_unix_nanos = now_unix_nanos();
            buffer.record_forget_if_current(&revision, forget, preview, forget_grace)
        })? {
            return Ok(response);
        }
    }
}

#[cfg(test)]
pub fn preview_transactional_forget_at(
    reader: &ResidentSpaceRead,
    forget: BufferedForget,
    grace: ForgetGrace,
) -> Result<ForgetResponse, OpError> {
    let mut buffer = TxnBuffer::default();
    let revision = buffer.forget_overlay_revision();
    let preview = ForgetOverlay::capture(&buffer, forget.memory_id).preview_transactional(
        reader,
        &forget,
        grace,
        || Ok(()),
        || forget.created_at_unix_nanos,
    );
    Ok(buffer
        .record_forget_if_current(&revision, forget, preview, grace)?
        .expect("fresh transaction preview"))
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
