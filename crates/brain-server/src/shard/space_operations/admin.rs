//! Restore, manual requeue and schema rebuild writes to one exact space.
//!
//! Each names its space by `(namespace, space)` and reaches no other: a
//! namespace, space or memory this shard does not hold answers not found.
//! A write that changes the generation commits as a one-member space
//! transaction, synced to the WAL before it applies and before it answers,
//! and replay applies it again to the same end state.

use std::num::NonZeroU64;
use std::sync::Arc;
use std::time::Instant;

use brain_core::{MemoryId, MemoryKind, NamespaceId, RequestId, SpaceId, SubjectId, TxnId};
use brain_metadata::api_keys::bits::{ENCODE, FORGET};
use brain_metadata::cascade::ForgetGrace;
use brain_metadata::recovery::memory::{
    read_space_admin_receipt, SpaceAdminOperation, SpaceAdminReceiptLookup, SpaceAdminResponse,
};
use brain_metadata::space_schema::{SchemaRebuildError, SchemaRebuildState, SchemaScan};
use brain_metadata::tables::memory::{flags, MemoryMetadata, MEMORIES_TABLE};
use brain_metadata::tables::slot_version::{has_retired, SLOT_VERSIONS_TABLE};
use brain_metadata::{
    preview_space_derivation_requeue, BackfillVisit, DerivationRequeueOutcome, MetadataDb,
    PlacementState, RowScope, SpacePlacements,
};
use brain_ops::handlers::forget::committed_restore_until;
use brain_ops::index::text_indexer::LexicalChange;
use brain_ops::writer::WalSinkError;
use brain_ops::{AdminRestoreOutcome, OpError, RequestCaller};
use brain_planner::executor::ResidentSpaceUse;
use brain_protocol::error::MemoryLifecycleReason;
use brain_protocol::{ReextractOutcome, ReextractResponse};
use brain_storage::wal::payload::{
    BackfillMode, BackfillPayload, DerivationRequeuePayload, DerivationRequeueSelector,
    RestorePayload, SchemaPage, SchemaPageNext, SpaceTransactionOperation, SpaceTransactionPayload,
};
use brain_storage::wal::Lsn;
use brain_storage::SpaceIdentity;
use brain_workers::workers::backfill::BackfillNext;
use redb::ReadableTable;
use uuid::Uuid;

use super::errors::{defers_maintenance, use_refusal};
use super::registry::{JobClass, SlotKey};
use super::transaction::{PendingTransaction, SettledTransaction};
use super::writes::{Effect, LaneCtx, Stage, StageError};
use super::{
    check_schema_deadline, now_unix_nanos, unavailable, SchemaPreparation, SpaceOperations,
};

const RESTORE_DOMAIN: &[u8] = b"brain:space-admin-restore";
const REQUEUE_DOMAIN: &[u8] = b"brain:space-admin-requeue";

/// What a derivation requeue of one space selected.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SpaceRequeueReport {
    /// Selected memories on the derivation queue once the requeue commits.
    pub queued: u64,
    /// Selected memories not queued: forgotten, or already derived.
    pub skipped: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpaceRequeueOutcome {
    /// The namespace, the space, or the selected memory is not held here.
    NotFound,
    Requeued(SpaceRequeueReport),
}

/// An operator restore of one memory of the space.
pub struct RestoreWrite {
    memory_id: MemoryId,
    caller: Option<AdminCaller>,
    forget_grace: ForgetGrace,
    clock: fn() -> Result<u64, OpError>,
}

/// A staged restore: its one-member transaction and the answer it gives once
/// applied.
pub struct PendingRestore {
    transaction: PendingTransaction,
    memory_id: MemoryId,
    answer: AdminRestoreOutcome,
}

/// An operator requeue of the space's memories for derivation.
pub struct RequeueWrite {
    selector: DerivationRequeueSelector,
}

/// A staged requeue: its one-member transaction and the answer it gives once
/// applied.
pub struct PendingRequeue {
    transaction: PendingTransaction,
    answer: SpaceRequeueOutcome,
}

/// An admitted page for one schema rebuild cursor.
pub struct SchemaPageWrite {
    page: SchemaPage,
    deadline: Instant,
    reservation: SchemaPreparation,
}

pub struct PendingSchemaPage {
    transaction: PendingTransaction,
    examined: u32,
    selected: usize,
    scan_complete: bool,
    _reservation: SchemaPreparation,
}

/// One backfill visit within the requested memory range.
pub struct BackfillWrite {
    after: Option<MemoryId>,
    last: MemoryId,
    extractor_ids: Vec<u32>,
    mode: BackfillMode,
}

pub struct PendingBackfill {
    transaction: PendingTransaction,
    visit: BackfillVisit,
}

/// A caller's retry of one memory's extraction.
pub struct ReextractWrite {
    memory_id: MemoryId,
    caller: AdminCaller,
}

pub struct PendingReextract {
    transaction: PendingTransaction,
    memory_id: MemoryId,
    existing: Option<ReextractResponse>,
}

struct AdminCaller {
    subject: SubjectId,
    request_id: RequestId,
    replay: super::super::AdminReplay,
}

impl AdminCaller {
    fn new(
        caller: &RequestCaller,
        subject: SubjectId,
        replay: super::super::AdminReplay,
    ) -> Result<Self, OpError> {
        Ok(Self {
            subject,
            request_id: caller.operation_key()?.into(),
            replay,
        })
    }

    fn hash(&self, domain: &[u8], ctx: &LaneCtx<'_>, memory_id: MemoryId) -> [u8; 32] {
        let mut body = [0; 32];
        body[..16].copy_from_slice(&memory_id.to_be_bytes());
        body[16..].copy_from_slice(&self.subject.to_bytes());
        request_hash(domain, ctx.namespace(), ctx.identity().space(), &body)
    }

    fn receipt(
        &self,
        txn: &redb::ReadTransaction,
        operation: SpaceAdminOperation,
        hash: [u8; 32],
    ) -> Result<Option<SpaceAdminResponse>, OpError> {
        match read_space_admin_receipt(txn, self.request_id, operation, hash)
            .map_err(unavailable)?
        {
            SpaceAdminReceiptLookup::Match(response) => {
                self.replay.mark();
                Ok(Some(response))
            }
            SpaceAdminReceiptLookup::Absent if !self.replay.required() => Ok(None),
            SpaceAdminReceiptLookup::Mismatch | SpaceAdminReceiptLookup::Absent => Err(
                OpError::Conflict("idempotency key already completed".into()),
            ),
        }
    }
}

impl SpaceOperations {
    /// Restore a soft-forgotten memory of `(namespace, space)` and revert the
    /// cascade its FORGET applied. A hard-forgotten memory, one forgotten
    /// whose FORGET grace has expired, or one with no tombstone time stays
    /// forgotten; an active memory is left as it is. The restored memory is
    /// re-indexed for keyword recall once its record applies.
    pub async fn restore_memory(
        self: Arc<Self>,
        namespace: String,
        space: SpaceId,
        memory_id: MemoryId,
    ) -> Result<AdminRestoreOutcome, OpError> {
        self.restore_memory_with_clock(namespace, space, memory_id, now_unix_nanos)
            .await
    }

    /// Restore a memory with the staging clock supplied by the caller.
    async fn restore_memory_with_clock(
        self: Arc<Self>,
        namespace: String,
        space: SpaceId,
        memory_id: MemoryId,
        clock: fn() -> Result<u64, OpError>,
    ) -> Result<AdminRestoreOutcome, OpError> {
        let Some(key) = self.admin_key(namespace, space).await? else {
            return Ok(AdminRestoreOutcome::NotFound);
        };
        if memory_id.namespace() != key.namespace() {
            return Ok(AdminRestoreOutcome::NotFound);
        }
        match self.submit_restore(key, memory_id, None, clock).await {
            Err(OpError::NotFound { what: "space", .. }) => Ok(AdminRestoreOutcome::NotFound),
            answer => answer,
        }
    }

    /// Restore a memory for the effective subject of an authenticated caller.
    pub async fn restore_for_caller(
        self: Arc<Self>,
        caller: RequestCaller,
        memory_id: MemoryId,
        replay: super::super::AdminReplay,
    ) -> Result<brain_protocol::RestoreResponse, OpError> {
        self.restore_for_caller_with_clock(caller, memory_id, now_unix_nanos, replay)
            .await
    }

    async fn restore_for_caller_with_clock(
        self: Arc<Self>,
        caller: RequestCaller,
        memory_id: MemoryId,
        clock: fn() -> Result<u64, OpError>,
        replay: super::super::AdminReplay,
    ) -> Result<brain_protocol::RestoreResponse, OpError> {
        caller.require(FORGET, "FORGET")?;
        if caller.space_id == SpaceId::NIL {
            return Err(OpError::SpaceRequired);
        }
        let subject = caller
            .mention_subject()
            .ok_or_else(|| OpError::InvalidField {
                field: "subject".into(),
                expected: None,
                actual: None,
                reason: "restore requires a subject".into(),
            })?;
        let key = self.slot_key(&caller).await?;
        let caller = AdminCaller::new(&caller, subject, replay)?;
        self.submit_restore(key, memory_id, Some(caller), clock)
            .await?
            .into_native(memory_id)
    }

    async fn submit_restore(
        self: Arc<Self>,
        key: SlotKey,
        memory_id: MemoryId,
        caller: Option<AdminCaller>,
        clock: fn() -> Result<u64, OpError>,
    ) -> Result<AdminRestoreOutcome, OpError> {
        let write = RestoreWrite {
            memory_id,
            caller,
            forget_grace: self.forget_grace,
            clock,
        };
        self.submit(key, write, JobClass::Foreground, None).await
    }

    #[cfg(test)]
    pub async fn reextract_for_caller(
        self: Arc<Self>,
        caller: RequestCaller,
        memory_id: MemoryId,
    ) -> Result<ReextractResponse, OpError> {
        self.reextract_with_replay(caller, memory_id, Default::default())
            .await
    }

    /// Retry extraction for one memory owned by the caller's effective subject.
    pub async fn reextract_with_replay(
        self: Arc<Self>,
        caller: RequestCaller,
        memory_id: MemoryId,
        replay: super::super::AdminReplay,
    ) -> Result<ReextractResponse, OpError> {
        caller.require(ENCODE, "REEXTRACT")?;
        if caller.space_id == SpaceId::NIL {
            return Err(OpError::SpaceRequired);
        }
        let subject = caller
            .mention_subject()
            .ok_or_else(|| OpError::InvalidField {
                field: "subject".into(),
                expected: None,
                actual: None,
                reason: "re-extract requires a subject".into(),
            })?;
        let key = self.slot_key(&caller).await?;
        let caller = AdminCaller::new(&caller, subject, replay)?;
        self.submit(
            key,
            ReextractWrite { memory_id, caller },
            JobClass::Foreground,
            None,
        )
        .await
    }

    /// Put the memories `selector` names in `(namespace, space)` back on the
    /// space's derivation queue and mark the space pending. Only an active
    /// memory with no committed derivation is queued.
    pub async fn requeue_derivations(
        self: Arc<Self>,
        namespace: String,
        space: SpaceId,
        selector: DerivationRequeueSelector,
    ) -> Result<SpaceRequeueOutcome, OpError> {
        let Some(key) = self.admin_key(namespace, space).await? else {
            return Ok(SpaceRequeueOutcome::NotFound);
        };
        if let DerivationRequeueSelector::Memory(memory_id) = selector {
            if memory_id.namespace() != key.namespace() {
                return Ok(SpaceRequeueOutcome::NotFound);
            }
        }
        match self
            .submit(key, RequeueWrite { selector }, JobClass::Foreground, None)
            .await
        {
            Err(OpError::NotFound { what: "space", .. }) => Ok(SpaceRequeueOutcome::NotFound),
            answer => answer,
        }
    }

    /// The space `(name, space)` names, when this shard holds the
    /// namespace's control store.
    async fn admin_key(
        self: &Arc<Self>,
        name: String,
        space: SpaceId,
    ) -> Result<Option<SlotKey>, OpError> {
        let operations = Arc::clone(self);
        let namespace = brain_blocking::spawn(move || operations.admin_namespace(&name)).await?;
        namespace
            .map(|namespace| SlotKey::new(namespace, space))
            .transpose()
    }

    /// The registered namespace `name` names, when this shard holds its
    /// control store.
    fn admin_namespace(&self, name: &str) -> Result<Option<NamespaceId>, OpError> {
        let txn = self.stores.shared().read_txn().map_err(unavailable)?;
        let Some(namespace) = brain_metadata::namespace::namespace_lookup_by_name(&txn, name)
            .map_err(unavailable)?
            .filter(|id| !id.is_system())
        else {
            return Ok(None);
        };
        let held = self
            .stores
            .catalog()
            .lookup(namespace)
            .is_some_and(|paths| paths.metadata_db().is_file());
        Ok(held.then_some(namespace))
    }
}

impl RestoreWrite {
    /// Answer a memory that cannot be restored, or yield the restore's
    /// one-member transaction.
    pub fn stage(self, ctx: &mut LaneCtx<'_>) -> Stage<AdminRestoreOutcome, PendingRestore> {
        self.try_stage(ctx).into()
    }

    fn try_stage(
        self,
        ctx: &mut LaneCtx<'_>,
    ) -> Result<Stage<AdminRestoreOutcome, PendingRestore>, StageError> {
        let memory_id = self.memory_id;
        let namespace = ctx.namespace();
        let space = ctx.identity().space();
        let keyed = self
            .caller
            .as_ref()
            .map(|caller| (caller, caller.hash(RESTORE_DOMAIN, ctx, memory_id)));
        if let Some((caller, hash)) = keyed {
            let receipt = ctx.records().with_scoped_snapshot(unavailable, |txn, _| {
                caller.receipt(txn, SpaceAdminOperation::Restore, hash)
            })?;
            if let Some(receipt) = receipt {
                let answer = match receipt {
                    SpaceAdminResponse::Restored(_) => AdminRestoreOutcome::Restored,
                    SpaceAdminResponse::AlreadyActive(_) => AdminRestoreOutcome::AlreadyActive,
                    _ => return Err(unexpected_admin_receipt().into()),
                };
                return Ok(Stage::Answer(Ok(answer)));
            }
        }
        if memory_id.namespace() != namespace {
            return Ok(Stage::Answer(Ok(AdminRestoreOutcome::NotFound)));
        }
        let target = space_restore_target(ctx.records(), memory_id)?;
        if let (Some(caller), RestoreTarget::Row(row)) = (&self.caller, &target) {
            if row.subject() != Some(caller.subject) {
                return Err(
                    OpError::Unauthorized("restore requires the original subject".into()).into(),
                );
            }
        }
        let now = (self.clock)()?;
        let outcome = restore_outcome(&target, now, self.forget_grace);
        let changes_memory = outcome == AdminRestoreOutcome::Restored;
        if !changes_memory && !(keyed.is_some() && outcome == AdminRestoreOutcome::AlreadyActive) {
            return Ok(Stage::Answer(Ok(outcome)));
        }
        let (request_id, hash) = keyed.map_or_else(
            || {
                (
                    RequestId(Uuid::now_v7()),
                    request_hash(RESTORE_DOMAIN, namespace, space, &memory_id.to_be_bytes()),
                )
            },
            |(caller, hash)| (caller.request_id, hash),
        );
        let member = SpaceTransactionOperation::restore(
            RestorePayload {
                memory_id,
                request_id,
                space_id: space,
                namespace_id: namespace,
            },
            hash,
            now,
        )
        .map_err(unavailable)?;
        let transaction = admin_transaction(ctx.identity(), now, member)?;
        if changes_memory {
            ctx.mark_links()?;
        }
        Ok(Stage::Append {
            record: transaction.wal_record(),
            pending: PendingRestore {
                transaction: PendingTransaction::restore(transaction),
                memory_id,
                answer: outcome,
            },
        })
    }
}

impl PendingRestore {
    /// Apply the restore at its synced LSN, then hand the restored memory to
    /// the keyword indexes.
    pub fn finish(
        self,
        ctx: &LaneCtx<'_>,
        outcome: Result<Lsn, WalSinkError>,
    ) -> (Effect, Result<AdminRestoreOutcome, OpError>) {
        let (mut effect, settled) = self.transaction.finish(ctx, outcome);
        let answer = settled.and_then(admin_settled).map(|()| self.answer);
        if let (AdminRestoreOutcome::Restored, Effect::Applied { lexical, .. }) =
            (self.answer, &mut effect)
        {
            match restored_document(ctx, self.memory_id) {
                Ok(Some(change)) => lexical.push(change),
                Ok(None) => {}
                Err(error) => tracing::warn!(
                    error = %error,
                    space = %ctx.identity().space().0,
                    "restored memory was not re-indexed for keyword recall"
                ),
            }
        }
        (effect, answer)
    }
}

impl ReextractWrite {
    pub fn stage(self, ctx: &mut LaneCtx<'_>) -> Stage<ReextractResponse, PendingReextract> {
        self.try_stage(ctx).into()
    }

    fn try_stage(
        self,
        ctx: &mut LaneCtx<'_>,
    ) -> Result<Stage<ReextractResponse, PendingReextract>, StageError> {
        let memory_id = self.memory_id;
        let namespace = ctx.namespace();
        let hash = self.caller.hash(REQUEUE_DOMAIN, ctx, memory_id);
        let preview = ctx
            .records()
            .with_scoped_snapshot(unavailable, |txn, scope| {
                if let Some(receipt) =
                    self.caller
                        .receipt(txn, SpaceAdminOperation::Reextract, hash)?
                {
                    let (memory_id, outcome, write_lsn) = match receipt {
                        SpaceAdminResponse::Queued {
                            memory_id,
                            write_lsn,
                        } => (memory_id, ReextractOutcome::Queued, write_lsn),
                        SpaceAdminResponse::AlreadyExtracted {
                            memory_id,
                            write_lsn,
                        } => (memory_id, ReextractOutcome::AlreadyExtracted, write_lsn),
                        _ => return Err(unexpected_admin_receipt()),
                    };
                    return Ok(Err(reextract_response(memory_id, outcome, write_lsn)));
                }
                let row =
                    scoped_memory_row(txn, scope, memory_id)?.ok_or_else(reextract_not_found)?;
                if row.subject() != Some(self.caller.subject) {
                    return Err(reextract_not_found());
                }
                MetadataDb::preview_positioned_reextract(txn, scope, memory_id)
                    .map(Ok)
                    .map_err(unavailable)
            })?;
        let preview = match preview {
            Ok(preview) => preview,
            Err(response) => return Ok(Stage::Answer(Ok(response))),
        };
        let DerivationRequeueOutcome::Selected(selected) = preview else {
            return Err(reextract_not_found().into());
        };
        let memory = selected.memory().ok_or_else(|| {
            OpError::Internal("re-extract preview omitted the memory outcome".into())
        })?;
        if memory.is_forgotten() {
            return Err(OpError::MemoryLifecycle(MemoryLifecycleReason::Forgotten).into());
        }
        let existing = memory.write_lsn().map(|write_lsn| {
            let outcome = if memory.is_queued() {
                ReextractOutcome::Queued
            } else {
                ReextractOutcome::AlreadyExtracted
            };
            reextract_response(memory_id, outcome, write_lsn)
        });

        let space = ctx.identity().space();
        let now = now_unix_nanos()?;
        let selector = DerivationRequeueSelector::Memory(memory_id);
        let member = SpaceTransactionOperation::requeue(
            DerivationRequeuePayload {
                namespace_id: namespace,
                space_id: space,
                selector,
            },
            self.caller.request_id,
            hash,
            now,
        )
        .map_err(unavailable)?;
        let transaction = admin_transaction(ctx.identity(), now, member)?;
        if existing.is_none() {
            ctx.mark_derivation()?;
            ctx.mark_links()?;
        }
        Ok(Stage::Append {
            record: transaction.wal_record(),
            pending: PendingReextract {
                transaction: PendingTransaction::admin(transaction),
                memory_id,
                existing,
            },
        })
    }
}

impl PendingReextract {
    pub fn finish(
        self,
        ctx: &LaneCtx<'_>,
        outcome: Result<Lsn, WalSinkError>,
    ) -> (Effect, Result<ReextractResponse, OpError>) {
        let (effect, settled) = self.transaction.finish(ctx, outcome);
        let answer = settled
            .and_then(admin_settled)
            .and_then(|()| match &effect {
                Effect::Applied { lsn, .. } => Ok(self.existing.unwrap_or_else(|| {
                    reextract_response(self.memory_id, ReextractOutcome::Queued, lsn.raw())
                })),
                Effect::Faulted { .. } => Err(OpError::Internal(
                    "re-extract settled without a write position".into(),
                )),
            });
        (effect, answer)
    }
}

fn reextract_response(
    memory_id: MemoryId,
    outcome: ReextractOutcome,
    write_lsn: u64,
) -> ReextractResponse {
    ReextractResponse {
        memory_id: memory_id.into(),
        outcome,
        write_lsn,
    }
}

fn unexpected_admin_receipt() -> OpError {
    OpError::Internal("admin receipt returned a response for another operation".into())
}

fn reextract_not_found() -> OpError {
    OpError::NotFound {
        what: "memory",
        detail: "memory not found".into(),
    }
}

impl SpaceOperations {
    /// Visit the next memory in a space's active generation.
    pub async fn backfill_next(
        self: Arc<Self>,
        namespace: NamespaceId,
        space: SpaceId,
        step: BackfillWrite,
    ) -> Result<BackfillNext, OpError> {
        let key = SlotKey::new(namespace, space)?;
        match self.submit(key, step, JobClass::Background, None).await {
            Ok(Some(visit)) => Ok(BackfillNext::Visit(visit)),
            Ok(None) | Err(OpError::NotFound { what: "space", .. }) => Ok(BackfillNext::Finished),
            Err(error) if defers_maintenance(&error) => Ok(BackfillNext::Deferred),
            Err(error @ OpError::NamespaceStorageUnavailable { .. }) => {
                let stores = self.stores.clone();
                let span = tracing::Span::current();
                brain_blocking::spawn(move || {
                    span.in_scope(|| {
                        let Some(paths) = stores.catalog().lookup(namespace) else {
                            return Err(error);
                        };
                        let control = stores.get(namespace).map_err(unavailable)?;
                        let placement =
                            SpacePlacements::new(control.db(), paths.uuid(), NonZeroU64::MIN)
                                .and_then(|placements| placements.lookup(space))
                                .map_err(unavailable)?;
                        match placement.map(|placement| placement.state()) {
                            None | Some(PlacementState::Retiring { .. }) => {
                                Ok(BackfillNext::Finished)
                            }
                            _ => Err(error),
                        }
                    })
                })
                .await
            }
            Err(error) => Err(error),
        }
    }
}

impl BackfillWrite {
    pub fn new(
        after: Option<MemoryId>,
        last: MemoryId,
        mut extractor_ids: Vec<u32>,
        mode: BackfillMode,
    ) -> Self {
        extractor_ids.sort_unstable();
        extractor_ids.dedup();
        Self {
            after,
            last,
            extractor_ids,
            mode,
        }
    }

    pub fn stage(self, ctx: &mut LaneCtx<'_>) -> Stage<Option<BackfillVisit>, PendingBackfill> {
        self.try_stage(ctx).into()
    }

    fn try_stage(
        self,
        ctx: &mut LaneCtx<'_>,
    ) -> Result<Stage<Option<BackfillVisit>, PendingBackfill>, StageError> {
        let visit = ctx
            .records()
            .with_scoped_snapshot(unavailable, |txn, scope| {
                MetadataDb::preview_backfill(
                    txn,
                    scope,
                    self.after,
                    self.last,
                    &self.extractor_ids,
                    self.mode,
                )
                .map_err(unavailable)
            })?;
        let Some(visit) = visit else {
            return Ok(Stage::Answer(Ok(None)));
        };
        if !visit.writes {
            return Ok(Stage::Answer(Ok(Some(visit))));
        }

        let namespace = ctx.namespace();
        let space = ctx.identity().space();
        let payload = BackfillPayload::new(
            namespace,
            space,
            visit.memory_id,
            self.extractor_ids,
            self.mode,
        )
        .map_err(unavailable)?;
        let mut body = Vec::with_capacity(17 + payload.extractor_ids().len() * 4);
        body.extend_from_slice(&visit.memory_id.to_be_bytes());
        body.push(self.mode as u8);
        for id in payload.extractor_ids() {
            body.extend_from_slice(&id.to_le_bytes());
        }
        let now = now_unix_nanos()?;
        let member = SpaceTransactionOperation::backfill(
            payload,
            RequestId(Uuid::now_v7()),
            request_hash(b"brain:space-admin-backfill", namespace, space, &body),
            now,
        )
        .map_err(unavailable)?;
        let transaction = admin_transaction(ctx.identity(), now, member)?;
        if self.mode == BackfillMode::Live {
            ctx.mark_derivation()?;
        }
        Ok(Stage::Append {
            record: transaction.wal_record(),
            pending: PendingBackfill {
                transaction: PendingTransaction::admin(transaction),
                visit,
            },
        })
    }
}

impl PendingBackfill {
    pub fn finish(
        self,
        ctx: &LaneCtx<'_>,
        outcome: Result<Lsn, WalSinkError>,
    ) -> (Effect, Result<Option<BackfillVisit>, OpError>) {
        let (effect, settled) = self.transaction.finish(ctx, outcome);
        let answer = settled.and_then(admin_settled).map(|()| Some(self.visit));
        (effect, answer)
    }
}

impl RequeueWrite {
    /// Answer a requeue that queues nothing new, or mark the space pending
    /// and yield the requeue's one-member transaction.
    pub fn stage(self, ctx: &mut LaneCtx<'_>) -> Stage<SpaceRequeueOutcome, PendingRequeue> {
        self.try_stage(ctx).into()
    }

    fn try_stage(
        self,
        ctx: &mut LaneCtx<'_>,
    ) -> Result<Stage<SpaceRequeueOutcome, PendingRequeue>, StageError> {
        let selector = self.selector;
        let namespace = ctx.namespace();
        let space = ctx.identity().space();
        let preview = ctx
            .records()
            .with_scoped_snapshot(unavailable, |txn, scope| {
                preview_space_derivation_requeue(txn, scope, selector).map_err(unavailable)
            })?;
        let selected = match preview {
            DerivationRequeueOutcome::MemoryNotFound => {
                return Ok(Stage::Answer(Ok(SpaceRequeueOutcome::NotFound)));
            }
            DerivationRequeueOutcome::Selected(selected) => selected,
        };
        let answer = SpaceRequeueOutcome::Requeued(SpaceRequeueReport {
            queued: selected.queued,
            skipped: selected.skipped,
        });
        if selected.queued > 0 {
            ctx.mark_derivation()?;
            ctx.mark_links()?;
        }
        if selected.newly_queued.is_empty() {
            return Ok(Stage::Answer(Ok(answer)));
        }
        let now = now_unix_nanos()?;
        let member = SpaceTransactionOperation::requeue(
            DerivationRequeuePayload {
                namespace_id: namespace,
                space_id: space,
                selector,
            },
            RequestId(Uuid::now_v7()),
            request_hash(REQUEUE_DOMAIN, namespace, space, &selector_bytes(selector)),
            now,
        )
        .map_err(unavailable)?;
        let transaction = admin_transaction(ctx.identity(), now, member)?;
        Ok(Stage::Append {
            record: transaction.wal_record(),
            pending: PendingRequeue {
                transaction: PendingTransaction::admin(transaction),
                answer,
            },
        })
    }
}

impl PendingRequeue {
    /// Apply the requeue at its synced LSN.
    pub fn finish(
        self,
        ctx: &LaneCtx<'_>,
        outcome: Result<Lsn, WalSinkError>,
    ) -> (Effect, Result<SpaceRequeueOutcome, OpError>) {
        let (effect, settled) = self.transaction.finish(ctx, outcome);
        let answer = settled.and_then(admin_settled).map(|()| self.answer);
        (effect, answer)
    }
}

impl SchemaPageWrite {
    pub fn new(page: SchemaPage, deadline: Instant, reservation: SchemaPreparation) -> Self {
        Self {
            page,
            deadline,
            reservation,
        }
    }

    pub fn stage(self, ctx: &mut LaneCtx<'_>) -> Stage<(), PendingSchemaPage> {
        self.try_stage(ctx).into()
    }

    fn try_stage(self, ctx: &mut LaneCtx<'_>) -> Result<Stage<(), PendingSchemaPage>, StageError> {
        let Self {
            page,
            deadline,
            reservation,
        } = self;
        check_schema_deadline(deadline)?;
        let identity = ctx.identity();
        if page.identity() != identity || page.namespace() != ctx.namespace() {
            return Err(OpError::Overloaded("schema page owner has changed".into()).into());
        }

        let transaction_id = TxnId(page.request_id().0);
        let receipt = ctx
            .records()
            .transaction_receipt(transaction_id)
            .map_err(use_refusal)?;
        if receipt.is_none() {
            check_schema_page_cursor(ctx, &page)?;
        }
        let examined = page.examined();
        let selected = page.selected().len();
        let scan_complete = page.next() == SchemaPageNext::Exhausted;
        let now = match receipt {
            Some(receipt) => receipt.committed_at_unix_nanos(),
            None => now_unix_nanos()?,
        };
        let member = SpaceTransactionOperation::schema_page(page, now).map_err(unavailable)?;
        let transaction =
            SpaceTransactionPayload::new_group(identity, transaction_id, now, vec![member])
                .map_err(unavailable)?;
        let record = transaction.wal_record();
        if let Some(receipt) = receipt {
            if *blake3::hash(&record.payload).as_bytes() != receipt.payload_digest() {
                return Err(
                    OpError::Conflict("schema page request has different contents".into()).into(),
                );
            }
            return Ok(Stage::Answer(Ok(())));
        }

        if selected != 0 {
            ctx.mark_derivation()?;
        }
        check_schema_deadline(deadline)?;
        Ok(Stage::Append {
            record,
            pending: PendingSchemaPage {
                transaction: PendingTransaction::admin(transaction),
                examined,
                selected,
                scan_complete,
                _reservation: reservation,
            },
        })
    }
}

impl PendingSchemaPage {
    pub fn finish(
        self,
        ctx: &LaneCtx<'_>,
        outcome: Result<Lsn, WalSinkError>,
    ) -> (Effect, Result<(), OpError>) {
        let (effect, settled) = self.transaction.finish(ctx, outcome);
        let answer = settled.and_then(admin_settled);
        if let Effect::Applied { lsn, .. } = &effect {
            tracing::debug!(
                wal_lsn = lsn.raw(),
                examined = self.examined,
                selected = self.selected,
                scan_complete = self.scan_complete,
                "schema rebuild page committed"
            );
        }
        (effect, answer)
    }
}

fn check_schema_page_cursor(ctx: &LaneCtx<'_>, page: &SchemaPage) -> Result<(), OpError> {
    ctx.records()
        .with_scoped_snapshot(use_refusal, |txn, scope| {
            let mut state = SchemaRebuildState::load_for_owner(txn, page.identity(), scope)
                .map_err(unavailable)?
                .ok_or_else(|| {
                    OpError::Overloaded(SchemaRebuildError::ScanExhausted.to_string())
                })?;
            let next_after = match page.next() {
                SchemaPageNext::After(after) => Some(after),
                SchemaPageNext::Exhausted => None,
            };
            state
                .advance_page(
                    page.target(),
                    SchemaScan::Scanning {
                        upper: page.upper(),
                        cutoff_lsn: page.cutoff_lsn(),
                        after: page.expected_after(),
                    },
                    next_after,
                    u64::from(page.examined()),
                    page.selected().len() as u64,
                )
                .map_err(|error| match error {
                    SchemaRebuildError::StaleTarget
                    | SchemaRebuildError::ScanExhausted
                    | SchemaRebuildError::StaleCursor => OpError::Overloaded(error.to_string()),
                    other => unavailable(other),
                })
        })
}

fn admin_settled(settled: SettledTransaction) -> Result<(), OpError> {
    match settled {
        SettledTransaction::Admin => Ok(()),
        SettledTransaction::Scoped(_) | SettledTransaction::Single(_) => Err(OpError::Internal(
            "operator write settled as a client operation".into(),
        )),
    }
}

/// The keyword-index document of a memory restored in the lane's space,
/// read with the generation's read keys.
fn restored_document(
    ctx: &LaneCtx<'_>,
    memory_id: MemoryId,
) -> Result<Option<LexicalChange>, OpError> {
    let content = ctx
        .reader()
        .memory_content_get(memory_id, ctx.keys())
        .map_err(unavailable)?;
    let Some((row, Some(text), _)) = content else {
        return Ok(None);
    };
    let source = row
        .open_source_context(Some(ctx.keys()), &text)
        .map_err(unavailable)?;
    Ok(Some(LexicalChange::memory_written(
        memory_id,
        ctx.identity().space(),
        text,
        source.as_ref(),
        row.kind().unwrap_or(MemoryKind::Episodic),
        row.ingested_at,
        row.session(),
    )))
}

/// What a space holds under the memory id a restore names.
enum RestoreTarget {
    /// The space's row for the memory, whatever its lifecycle.
    Row(Box<MemoryMetadata>),
    /// The space reclaimed the memory: its row is gone and its slot has
    /// retired it. Reclaim removes only a tombstone past its grace, so the
    /// restore window of a reclaimed memory has closed.
    Reclaimed,
    /// The space never held the memory.
    Absent,
}

/// What restoring `target` answers at `now` under a FORGET grace of `grace`
/// nanoseconds. A forgotten memory with no tombstone time cannot prove it is
/// inside the grace period, so it stays forgotten as past grace, and a
/// reclaimed memory answers past grace whether or not its row is still held.
fn restore_outcome(target: &RestoreTarget, now: u64, grace: ForgetGrace) -> AdminRestoreOutcome {
    let row = match target {
        RestoreTarget::Absent => return AdminRestoreOutcome::NotFound,
        RestoreTarget::Reclaimed => return AdminRestoreOutcome::PastGrace,
        RestoreTarget::Row(row) => row,
    };
    if row.flags & flags::HARD_FORGOTTEN != 0 {
        AdminRestoreOutcome::HardForgotten
    } else if row.is_active() {
        AdminRestoreOutcome::AlreadyActive
    } else if committed_restore_until(row, grace).is_none_or(|deadline| now >= deadline) {
        AdminRestoreOutcome::PastGrace
    } else {
        AdminRestoreOutcome::Restored
    }
}

/// What this generation holds under `memory_id`: its row, the evidence that
/// the space reclaimed it, or nothing. Both are read from one snapshot.
fn space_restore_target(
    operation: &ResidentSpaceUse,
    memory_id: MemoryId,
) -> Result<RestoreTarget, OpError> {
    operation.with_scoped_snapshot(unavailable, |txn, scope| {
        if let Some(row) = scoped_memory_row(txn, scope, memory_id)? {
            return Ok(RestoreTarget::Row(Box::new(row)));
        }
        let versions = match txn.open_table(SLOT_VERSIONS_TABLE) {
            Ok(table) => table,
            Err(redb::TableError::TableDoesNotExist(_)) => return Ok(RestoreTarget::Absent),
            Err(error) => return Err(unavailable(error)),
        };
        Ok(if has_retired(&versions, memory_id).map_err(unavailable)? {
            RestoreTarget::Reclaimed
        } else {
            RestoreTarget::Absent
        })
    })
}

fn scoped_memory_row(
    txn: &redb::ReadTransaction,
    scope: RowScope,
    memory_id: MemoryId,
) -> Result<Option<MemoryMetadata>, OpError> {
    let table = match txn.open_table(MEMORIES_TABLE) {
        Ok(table) => table,
        Err(redb::TableError::TableDoesNotExist(_)) => return Ok(None),
        Err(error) => return Err(unavailable(error)),
    };
    let row = table
        .get(memory_id.to_be_bytes())
        .map_err(unavailable)?
        .map(|guard| guard.value());
    Ok(row.filter(|row| RowScope::from_bytes(row.namespace_id, row.space_id_bytes) == scope))
}

/// A one-member operator transaction of the generation `identity`.
fn admin_transaction(
    identity: SpaceIdentity,
    at_unix_nanos: u64,
    member: SpaceTransactionOperation,
) -> Result<SpaceTransactionPayload, OpError> {
    SpaceTransactionPayload::new_group(identity, TxnId(Uuid::now_v7()), at_unix_nanos, vec![member])
        .map_err(unavailable)
}

fn request_hash(domain: &[u8], namespace: NamespaceId, space: SpaceId, body: &[u8]) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(domain);
    hasher.update(&namespace.raw().to_le_bytes());
    hasher.update(&<[u8; 16]>::from(space));
    hasher.update(body);
    *hasher.finalize().as_bytes()
}

fn selector_bytes(selector: DerivationRequeueSelector) -> Vec<u8> {
    match selector {
        DerivationRequeueSelector::Memory(memory_id) => {
            let mut bytes = vec![0];
            bytes.extend_from_slice(&memory_id.to_be_bytes());
            bytes
        }
        DerivationRequeueSelector::CreatedSince { unix_nanos } => {
            let mut bytes = vec![1];
            bytes.extend_from_slice(&unix_nanos.to_le_bytes());
            bytes
        }
        DerivationRequeueSelector::All => vec![2],
    }
}

#[cfg(test)]
mod tests {
    use brain_core::{MemoryId, MemoryKind, SessionId, SpaceId, TrustTier};
    use brain_metadata::tables::memory::{flags, MemoryMetadata};
    use brain_metadata::{MetadataDb, SpacePlacements};
    use brain_ops::{AdminRestoreOutcome, RequestCaller};
    use brain_planner::executor::context::NamespaceStores;
    use brain_storage::{ShardPaths, SpaceGenerationPaths};
    use redb::{ReadableDatabase, ReadableTableMetadata};

    use super::super::published_encode_fixture;
    use super::{
        restore_outcome, BackfillNext, ForgetGrace, ReadableTable, RestoreTarget, MEMORIES_TABLE,
    };
    use std::{num::NonZeroU64, sync::Arc, time::Duration};

    const NOW: u64 = 1_000_000;

    fn forgotten(tombstoned_at: Option<u64>) -> MemoryMetadata {
        forgotten_in(
            MemoryId::pack(1, 1, 1),
            SpaceId::from([5; 16]),
            tombstoned_at,
        )
    }

    fn forgotten_in(
        memory_id: MemoryId,
        space: SpaceId,
        tombstoned_at: Option<u64>,
    ) -> MemoryMetadata {
        let mut row = MemoryMetadata::new_active(
            memory_id,
            memory_id.namespace(),
            space,
            SessionId(0),
            1,
            1,
            None,
            TrustTier::Observed,
            MemoryKind::Episodic,
            [0; 16],
            0.5,
            4,
            0,
        );
        row.flags &= !flags::ACTIVE;
        row.tombstoned_at_unix_nanos = tombstoned_at;
        row
    }

    #[test]
    fn memories_restore_lane_projects_committed_deadline() {
        let grace = ForgetGrace::new(Duration::from_nanos(100)).unwrap();
        let row = forgotten(Some(NOW - 100));
        assert_eq!(super::committed_restore_until(&row, grace), Some(NOW));
        assert_eq!(
            restore_outcome(&RestoreTarget::Row(Box::new(row.clone())), NOW - 1, grace),
            AdminRestoreOutcome::Restored
        );
        assert_eq!(
            restore_outcome(&RestoreTarget::Row(Box::new(row.clone())), NOW, grace),
            AdminRestoreOutcome::PastGrace
        );
        assert_eq!(
            restore_outcome(&RestoreTarget::Row(Box::new(forgotten(None))), NOW, grace),
            AdminRestoreOutcome::PastGrace
        );
        let mut hard = row;
        hard.flags |= flags::HARD_FORGOTTEN;
        assert_eq!(super::committed_restore_until(&hard, grace), None);
    }

    fn published_records(
        root: &std::path::Path,
        caller: &RequestCaller,
    ) -> (
        NamespaceStores,
        brain_core::NamespaceId,
        SpaceGenerationPaths,
    ) {
        let shard_root = root.join("0");
        let shared = Arc::new(MetadataDb::open(ShardPaths::at(&shard_root).metadata_db()).unwrap());
        let read = shared.read_txn().unwrap();
        let namespace =
            brain_metadata::namespace::namespace_lookup_by_name(&read, &caller.namespace)
                .unwrap()
                .unwrap();
        drop(read);
        let stores = NamespaceStores::try_new(shared, &shard_root).unwrap();
        let control = stores.get(namespace).unwrap();
        let paths = stores.catalog().lookup(namespace).unwrap();
        let placement = SpacePlacements::new(control.db(), paths.uuid(), NonZeroU64::MIN)
            .unwrap()
            .lookup(caller.space_id)
            .unwrap()
            .unwrap();
        let identity = placement.intent().identity();
        let records = SpaceGenerationPaths::new(&shard_root, &paths, identity).unwrap();
        (stores, namespace, records)
    }

    #[test]
    fn backfill_defers_a_draining_generation_until_reopen() {
        use brain_ops::{writer::channel_wal_sink, RedbCommittedWatermark};

        use super::{BackfillMode, BackfillWrite, JobClass, SpaceOperations};

        let (root, keys, caller) = published_encode_fixture();
        let (stores, namespace, _) = published_records(root.path(), &caller);
        glommio::LocalExecutorBuilder::default()
            .spawn(move || async move {
                glommio::timer::timeout(Duration::from_secs(15), async move {
                    let (wal, drain) = channel_wal_sink();
                    let machine = brain_core::bounds::active();
                    let owner = Arc::new(
                        SpaceOperations::with_bounds(
                            stores,
                            Some(keys),
                            wal.clone(),
                            RedbCommittedWatermark::new(),
                            super::super::RegistryBounds::for_shard(
                                machine,
                                machine.requests_per_shard,
                            )
                            .with_service_deadline(Duration::from_secs(2)),
                            None,
                            Default::default(),
                            super::super::stats_rebuild::test_executor(),
                            None,
                        )
                        .unwrap(),
                    );
                    let key = owner.slot_key(&caller).await.unwrap();
                    let published = owner
                        .published(key, JobClass::Foreground, None)
                        .await
                        .unwrap();
                    let read = published.records().try_read(published.identity()).unwrap();
                    drop(published);
                    owner.registry.evict_once_idle().await;
                    assert!(owner.registry.resident(key).is_none());

                    let step = || {
                        owner.clone().backfill_next(
                            namespace,
                            key.space(),
                            BackfillWrite::new(
                                None,
                                MemoryId::from_raw(u128::MAX),
                                vec![7],
                                BackfillMode::Live,
                            ),
                        )
                    };
                    assert_eq!(step().await.unwrap(), BackfillNext::Deferred);
                    assert!(owner.registry.resident(key).is_none());
                    drop(read);

                    assert_eq!(step().await.unwrap(), BackfillNext::Finished);
                    assert!(owner.registry.resident(key).is_some());
                    owner.close().await;
                    assert!(matches!(drain.try_recv(), Err(flume::TryRecvError::Empty)));
                    Ok(())
                })
                .await
                .expect("backfill fixture timed out");
            })
            .unwrap()
            .join()
            .unwrap();
    }

    #[test]
    fn memories_backfill_space_job() {
        use brain_metadata::tables::extraction_queue::EXTRACTION_QUEUE_TABLE;
        use brain_metadata::tables::worker_checkpoints::{
            CheckpointSubject, WORKER_CHECKPOINTS_TABLE,
        };
        use brain_metadata::{
            extraction_queue_len, BACKFILL_DRY_RUN_WORKER_ID, BACKFILL_WORKER_ID,
        };
        use brain_ops::{writer::channel_wal_sink, RedbCommittedWatermark};
        use brain_storage::wal::WalRecordKind;

        use super::{
            unavailable, BackfillMode, BackfillWrite, Lsn, OpError, SpaceOperations, WalSinkError,
        };

        let (root, keys, caller) = published_encode_fixture();
        let (stores, namespace, records) = published_records(root.path(), &caller);
        let space = caller.space_id;
        let memory = move |slot| MemoryId::pack(namespace.raw(), slot, 1);
        {
            let db = redb::Database::open(records.records()).unwrap();
            let txn = db.begin_write().unwrap();
            {
                let mut table = txn.open_table(MEMORIES_TABLE).unwrap();
                for slot in 1..=12 {
                    let id = memory(slot);
                    let mut row = forgotten_in(id, space, None);
                    row.flags |= flags::ACTIVE;
                    table.insert(id.to_be_bytes(), row).unwrap();
                }
            }
            txn.commit().unwrap();
        }

        glommio::LocalExecutorBuilder::default()
            .spawn(move || async move {
                glommio::timer::timeout(Duration::from_secs(15), async move {
                    let (wal, drain) = channel_wal_sink();
                    let owner = Arc::new(
                        SpaceOperations::new(
                            stores,
                            Some(keys),
                            wal,
                            RedbCommittedWatermark::new(),
                        )
                        .unwrap(),
                    );
                    let key = owner.slot_key(&caller).await.unwrap();
                    assert!(owner.registry.resident(key).is_none());
                    let visit = |after, mode| {
                        owner.clone().backfill_next(
                            namespace,
                            space,
                            BackfillWrite::new(after, memory(12), vec![7, 11], mode),
                        )
                    };
                    let sync = |lsn| {
                        let drain = &drain;
                        async move {
                            let message = drain.recv_async().await.unwrap();
                            assert_eq!(message.records.len(), 1);
                            assert_eq!(message.records[0].kind, WalRecordKind::SpaceTransaction);
                            message.reply.send(Ok(vec![Lsn(lsn)])).unwrap();
                        }
                    };

                    let (first, ()) = tokio::join!(visit(None, BackfillMode::Live), sync(1));
                    let BackfillNext::Visit(first) = first.unwrap() else {
                        panic!("expected the first live visit");
                    };
                    assert_eq!(first.memory_id, memory(1));
                    assert_eq!(first.pairs.completed, 2);
                    assert_eq!(first.pairs.skipped, 0);

                    let BackfillNext::Visit(repeated) =
                        visit(None, BackfillMode::Live).await.unwrap()
                    else {
                        panic!("expected a repeated live visit");
                    };
                    assert_eq!(repeated.memory_id, memory(1));
                    assert_eq!(repeated.pairs.completed, 0);
                    assert_eq!(repeated.pairs.skipped, 2);
                    assert!(matches!(drain.try_recv(), Err(flume::TryRecvError::Empty)));

                    let after_first = Some(memory(1));
                    let (dry_run, ()) =
                        tokio::join!(visit(after_first, BackfillMode::DryRun), sync(2));
                    let BackfillNext::Visit(dry_run) = dry_run.unwrap() else {
                        panic!("expected a dry-run visit");
                    };
                    assert_eq!(dry_run.memory_id, memory(2));
                    assert_eq!(dry_run.pairs.completed, 2);
                    assert_eq!(
                        visit(Some(memory(12)), BackfillMode::Live).await.unwrap(),
                        BackfillNext::Finished
                    );
                    assert_eq!(
                        owner
                            .clone()
                            .backfill_next(
                                namespace,
                                SpaceId::from([99; 16]),
                                BackfillWrite::new(
                                    None,
                                    memory(12),
                                    vec![7, 11],
                                    BackfillMode::Live
                                ),
                            )
                            .await
                            .unwrap(),
                        BackfillNext::Finished,
                    );

                    let published = owner.registry.resident(key).unwrap();
                    let inspect_records = || {
                        published
                            .records()
                            .try_read(published.identity())
                            .unwrap()
                            .with_scoped_snapshot(unavailable, |txn, _| {
                                assert_eq!(extraction_queue_len(txn).unwrap(), 1);
                                assert!(txn
                                    .open_table(EXTRACTION_QUEUE_TABLE)
                                    .unwrap()
                                    .get(memory(1).to_be_bytes())
                                    .unwrap()
                                    .is_some());
                                let checkpoints = txn.open_table(WORKER_CHECKPOINTS_TABLE).unwrap();
                                for extractor_id in [7, 11] {
                                    let subject = |slot| {
                                        CheckpointSubject::MemoryExtractor {
                                            memory: memory(slot).to_be_bytes(),
                                            extractor_id,
                                        }
                                        .encode()
                                    };
                                    for (worker, slot) in
                                        [(BACKFILL_WORKER_ID, 1), (BACKFILL_DRY_RUN_WORKER_ID, 2)]
                                    {
                                        assert!(checkpoints
                                            .get((worker, subject(slot).as_slice()))
                                            .unwrap()
                                            .unwrap()
                                            .value()
                                            .is_completed());
                                    }
                                    assert!(checkpoints
                                        .get((BACKFILL_WORKER_ID, subject(2).as_slice()))
                                        .unwrap()
                                        .is_none());
                                }
                                Ok(())
                            })
                            .unwrap();
                    };
                    inspect_records();
                    let slot = owner.registry.slot(key).unwrap();
                    owner
                        .registry
                        .begin_retire(
                            &slot,
                            brain_core::RequestId(uuid::Uuid::from_bytes([98; 16])),
                        )
                        .unwrap();
                    assert_eq!(
                        visit(after_first, BackfillMode::Live).await.unwrap(),
                        BackfillNext::Finished,
                    );
                    assert!(owner.registry.abort_retire(&slot));
                    drop(slot);
                    let fail = async {
                        let message = drain.recv_async().await.unwrap();
                        assert_eq!(message.records.len(), 1);
                        message
                            .reply
                            .send(Err(WalSinkError::Internal(
                                "injected append failure".into(),
                            )))
                            .unwrap();
                    };
                    let (failed, ()) = tokio::join!(visit(after_first, BackfillMode::Live), fail);
                    assert!(matches!(failed, Err(OpError::PermanentFault(_))));
                    inspect_records();

                    drop(published);
                    owner.close().await;
                    Ok(())
                })
                .await
                .expect("backfill lane fixture timed out");
            })
            .unwrap()
            .join()
            .unwrap();
    }

    async fn join_shard(joiner: crate::shard::ShardJoiner) {
        let span = tracing::Span::current();
        tokio::task::spawn_blocking(move || span.in_scope(|| joiner.join()))
            .await
            .unwrap()
            .unwrap();
    }

    #[tokio::test(flavor = "current_thread")]
    async fn memories_restore_lane_single_write_uses_spawn_grace() {
        use brain_metadata::api_keys::bits::FORGET;
        use brain_ops::DispatchOutcome;
        use brain_protocol::{
            EncodeRequest, ForgetMode, ForgetRequest, RequestBody, ResponseBody, WaitMode,
        };

        use crate::shard::{tests::stub_dispatcher, ShardSpawnConfig};

        let (root, keys, fixture_caller) = published_encode_fixture();
        let caller = RequestCaller::from_scope(
            fixture_caller.space_id,
            fixture_caller.org_id,
            fixture_caller.user_id,
            fixture_caller.namespace,
            fixture_caller.permissions | FORGET,
        );
        let config = || {
            let mut config = ShardSpawnConfig::new(root.path(), stub_dispatcher())
                .with_fixture_key_sources()
                .with_generation_custody(Some(Arc::clone(&keys)))
                .with_fixture_extractor_drain_disabled();
            config.rerank.enabled = false;
            config.forget_grace = ForgetGrace::new(Duration::from_secs(60)).unwrap();
            config
        };
        let (handle, joiner) =
            crate::shard::space_operations::spawn_fixture_shard(config()).unwrap();
        let encoded = handle
            .dispatch_op(
                RequestBody::Encode(EncodeRequest {
                    source_context: None,
                    text: "A memory within the default forget grace.".into(),
                    session_id: 1,
                    txn_id: None,
                    act_as: None,
                    wait: WaitMode::Ack,
                    allow_duplicates: true,
                }),
                caller.clone(),
                tracing::Span::none(),
            )
            .await
            .unwrap();
        let DispatchOutcome::Single(ResponseBody::Encode(encoded)) = encoded else {
            panic!("expected an encode acknowledgment");
        };
        let forgotten = handle
            .dispatch_op(
                RequestBody::Forget(ForgetRequest {
                    memory_id: encoded.memory_id,
                    mode: ForgetMode::Soft,
                    txn_id: None,
                    act_as: None,
                }),
                caller.clone(),
                tracing::Span::none(),
            )
            .await
            .unwrap();
        assert!(matches!(
            forgotten,
            DispatchOutcome::Single(ResponseBody::Forget(_))
        ));
        drop(handle);
        join_shard(joiner).await;

        let memory_id = MemoryId::from(encoded.memory_id);
        let (_, _, records) = published_records(root.path(), &caller);
        {
            let one_hour = Duration::from_secs(3_600);
            let tombstoned_at =
                brain_ops::clock::now_unix_nanos() - u64::try_from(one_hour.as_nanos()).unwrap();
            let db = redb::Database::open(records.records()).unwrap();
            let txn = db.begin_write().unwrap();
            {
                let mut table = txn.open_table(MEMORIES_TABLE).unwrap();
                let key = memory_id.to_be_bytes();
                let mut row = table.get(key).unwrap().unwrap().value();
                assert!(!row.is_active());
                assert!(row.tombstoned_at_unix_nanos.is_some());
                row.tombstoned_at_unix_nanos = Some(tombstoned_at);
                table.insert(key, row).unwrap();
            }
            txn.commit().unwrap();
        }

        let (handle, joiner) =
            crate::shard::space_operations::spawn_fixture_shard(config()).unwrap();
        let outcome = handle
            .restore_memory(caller.namespace, caller.space_id, memory_id)
            .await;
        drop(handle);
        join_shard(joiner).await;

        assert_eq!(outcome.unwrap(), AdminRestoreOutcome::PastGrace);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn memories_restore_reextract_idempotency() {
        use brain_metadata::api_keys::bits::FULL;
        use brain_ops::{DispatchOutcome, OpError};
        use brain_protocol::envelope::RequestEnvelope;
        use brain_protocol::{
            EncodeRequest, ForgetMode, ForgetRequest, ReextractOutcome, ReextractRequest,
            RequestBody, ResponseBody, RestoreOutcome, RestoreRequest, WaitMode,
        };

        use crate::shard::{tests::stub_dispatcher, DispatchError, ShardSpawnConfig};

        let (root, keys, fixture_caller) = published_encode_fixture();
        let caller = RequestCaller::from_scope(
            fixture_caller.space_id,
            fixture_caller.org_id,
            fixture_caller.user_id,
            fixture_caller.namespace,
            FULL,
        );
        let config = || {
            let mut config = ShardSpawnConfig::new(root.path(), stub_dispatcher())
                .with_fixture_key_sources()
                .with_generation_custody(Some(Arc::clone(&keys)))
                .with_fixture_extractor_drain_disabled();
            config.rerank.enabled = false;
            config
        };
        let (handle, joiner) =
            crate::shard::space_operations::spawn_fixture_shard(config()).unwrap();
        let encode = |text: &str| {
            handle.dispatch_op(
                RequestBody::Encode(EncodeRequest {
                    source_context: None,
                    text: text.into(),
                    session_id: 1,
                    txn_id: None,
                    act_as: None,
                    wait: WaitMode::Ack,
                    allow_duplicates: true,
                }),
                caller.clone(),
                tracing::Span::none(),
            )
        };
        let DispatchOutcome::Single(ResponseBody::Encode(first)) =
            encode("The office opens on Monday.").await.unwrap()
        else {
            panic!("expected the first encode acknowledgement");
        };
        let DispatchOutcome::Single(ResponseBody::Encode(second)) =
            encode("The lab opens on Tuesday.").await.unwrap()
        else {
            panic!("expected the second encode acknowledgement");
        };
        handle
            .dispatch_op(
                RequestBody::Forget(ForgetRequest {
                    memory_id: first.memory_id,
                    mode: ForgetMode::Soft,
                    txn_id: None,
                    act_as: None,
                }),
                caller.clone(),
                tracing::Span::none(),
            )
            .await
            .unwrap();

        let restore = |memory_id| {
            RequestBody::Restore(RestoreRequest {
                memory_id,
                act_as: None,
            })
        };
        let reextract = |memory_id| {
            RequestBody::Reextract(ReextractRequest {
                memory_id,
                act_as: None,
            })
        };
        let dispatch = |handle: &crate::shard::ShardHandle, body, key: u8| {
            let handle = handle.clone();
            let caller = caller.clone();
            async move {
                handle
                    .dispatch_operation(
                        body,
                        caller,
                        tracing::Span::none(),
                        RequestEnvelope {
                            idempotency_key: Some([key; 16]),
                            ..RequestEnvelope::default()
                        },
                        brain_telemetry::StageClock::start(),
                        None,
                    )
                    .await
                    .unwrap()
            }
        };

        let restored = dispatch(&handle, restore(first.memory_id), 81).await;
        let active = dispatch(&handle, restore(first.memory_id), 82).await;
        let queued = dispatch(&handle, reextract(second.memory_id), 83).await;
        drop(handle);
        join_shard(joiner).await;

        let (_, _, records) = published_records(root.path(), &caller);
        let counts = || {
            let db = redb::Database::open(records.records()).unwrap();
            let txn = db.begin_read().unwrap();
            let rows = txn.open_table(MEMORIES_TABLE).unwrap();
            (
                rows.len().unwrap(),
                brain_metadata::extraction_queue_len(&txn).unwrap(),
            )
        };
        let before_retry = counts();
        assert_eq!(before_retry.0, 2);
        assert!(before_retry.1 > 0);

        let (handle, joiner) =
            crate::shard::space_operations::spawn_fixture_shard(config()).unwrap();
        for (key, initial, expected) in [
            (81, restored, RestoreOutcome::Restored),
            (82, active, RestoreOutcome::AlreadyActive),
        ] {
            let DispatchOutcome::Single(ResponseBody::Restore(original)) = initial.result.unwrap()
            else {
                panic!("expected a restore response");
            };
            assert_eq!(original.outcome, expected);
            assert!(!initial.receipt.replayed);
            let retry = dispatch(&handle, restore(first.memory_id), key).await;
            let DispatchOutcome::Single(ResponseBody::Restore(response)) = retry.result.unwrap()
            else {
                panic!("expected a restore replay");
            };
            assert_eq!(response, original);
            assert_eq!(retry.receipt, initial.receipt.into_replayed());
        }
        let DispatchOutcome::Single(ResponseBody::Reextract(original)) = queued.result.unwrap()
        else {
            panic!("expected a re-extract response");
        };
        assert_eq!(original.outcome, ReextractOutcome::Queued);
        assert!(!queued.receipt.replayed);
        let retry = dispatch(&handle, reextract(second.memory_id), 83).await;
        let DispatchOutcome::Single(ResponseBody::Reextract(response)) = retry.result.unwrap()
        else {
            panic!("expected a re-extract replay");
        };
        assert_eq!(response, original);
        assert_eq!(retry.receipt, queued.receipt.into_replayed());

        let durable_retry = handle
            .dispatch_operation(
                reextract(second.memory_id),
                caller.clone().with_operation_key([83; 16]),
                tracing::Span::none(),
                RequestEnvelope::default(),
                brain_telemetry::StageClock::start(),
                None,
            )
            .await
            .unwrap();
        let DispatchOutcome::Single(ResponseBody::Reextract(response)) =
            durable_retry.result.unwrap()
        else {
            panic!("expected a replay from the generation receipt");
        };
        assert_eq!(response, original);
        assert!(durable_retry.receipt.replayed);

        for (body, key) in [
            (restore(second.memory_id), 81),
            (reextract(first.memory_id), 83),
        ] {
            let refused = dispatch(&handle, body, key).await;
            assert!(matches!(
                refused.result,
                Err(DispatchError::Op(OpError::Conflict(message)))
                    if message == "idempotency key already completed"
            ));
            assert!(!refused.receipt.replayed);
        }
        drop(handle);
        join_shard(joiner).await;
        assert_eq!(counts(), before_retry);
    }

    #[test]
    fn memories_restore_lane_checks_authority_and_lifecycle_before_wal() {
        use brain_core::SubjectId;
        use brain_metadata::api_keys::bits::FORGET;
        use brain_ops::writer::channel_wal_sink;
        use brain_ops::{OpError, RedbCommittedWatermark};
        use brain_protocol::error::MemoryLifecycleReason;

        use super::super::SpaceOperations;

        const DAY: Duration = Duration::from_secs(86_400);
        const DEADLINE: u64 = NOW + DAY.as_nanos() as u64;

        let (root, keys, caller) = published_encode_fixture();
        let (stores, namespace, records) = published_records(root.path(), &caller);
        let subject = SubjectId::from_bytes([23; 16]);
        let memory_id = MemoryId::pack(namespace.raw(), 1, 1);
        let missing_time = MemoryId::pack(namespace.raw(), 2, 1);
        let hard = MemoryId::pack(namespace.raw(), 3, 1);
        let foreign = MemoryId::pack(namespace.raw(), 5, 1);
        let absent = MemoryId::pack(namespace.raw(), 6, 1);
        {
            let db = redb::Database::open(records.records()).unwrap();
            let txn = db.begin_write().unwrap();
            {
                let mut table = txn.open_table(MEMORIES_TABLE).unwrap();
                let mut soft = forgotten_in(memory_id, caller.space_id, Some(NOW));
                soft.subject_bytes = Some(subject.to_bytes());
                let mut untimed = forgotten_in(missing_time, caller.space_id, None);
                untimed.subject_bytes = soft.subject_bytes;
                let mut hard_row = forgotten_in(hard, caller.space_id, Some(NOW));
                hard_row.subject_bytes = soft.subject_bytes;
                hard_row.flags |= flags::HARD_FORGOTTEN;
                let mut foreign_row = forgotten_in(foreign, SpaceId::from([91; 16]), Some(NOW));
                foreign_row.subject_bytes = soft.subject_bytes;
                for (id, row) in [
                    (memory_id, soft),
                    (missing_time, untimed),
                    (hard, hard_row),
                    (foreign, foreign_row),
                ] {
                    table.insert(id.to_be_bytes(), row).unwrap();
                }
            }
            txn.commit().unwrap();
        }

        glommio::LocalExecutorBuilder::default()
            .spawn(move || async move {
                glommio::timer::timeout(Duration::from_secs(10), async move {
                    let (wal, drain) = channel_wal_sink();
                    let owner = Arc::new(
                        SpaceOperations::new(stores, Some(keys), wal, RedbCommittedWatermark::new())
                            .unwrap()
                            .with_forget_grace(ForgetGrace::new(DAY).unwrap()),
                    );
                    let mut caller = caller.delegated(Some(subject)).with_operation_key([17; 16]);
                    caller.permissions &= !FORGET;
                    assert!(matches!(
                        owner.clone().restore_for_caller(caller.clone(), memory_id, Default::default()).await,
                        Err(OpError::Unauthorized(_))
                    ));
                    caller.permissions |= FORGET;
                    for other in [None, Some(SubjectId::from_bytes([24; 16]))] {
                        let answer = owner.clone()
                            .restore_for_caller_with_clock(caller.clone().delegated(other), memory_id, || Ok(NOW), Default::default())
                            .await;
                        assert!(match other {
                            None => matches!(answer, Err(OpError::InvalidField { .. })),
                            Some(_) => matches!(answer, Err(OpError::Unauthorized(_))),
                        });
                    }
                    for id in [foreign, absent] {
                        assert!(matches!(
                            owner.clone().restore_for_caller(caller.clone(), id, Default::default()).await,
                            Err(OpError::NotFound { what: "memory", .. })
                        ));
                    }
                    for id in [memory_id, missing_time] {
                        assert!(matches!(
                            owner.clone()
                                .restore_for_caller_with_clock(caller.clone(), id, || Ok(DEADLINE), Default::default()).await,
                            Err(OpError::MemoryLifecycle(MemoryLifecycleReason::RestoreWindowClosed))
                        ));
                    }
                    assert!(matches!(
                        owner.clone().restore_for_caller(caller.clone(), hard, Default::default()).await,
                        Err(OpError::MemoryLifecycle(MemoryLifecycleReason::HardForgotten))
                    ));
                    assert!(matches!(drain.try_recv(), Err(flume::TryRecvError::Empty)));

                    let inside_grace = owner.clone().restore_for_caller_with_clock(
                        caller,
                        memory_id,
                        || Ok(DEADLINE - 1),
                        Default::default(),
                    );
                    tokio::select! {
                        answer = inside_grace => panic!("restore inside grace answered before WAL: {answer:?}"),
                        append = drain.recv_async() => assert_eq!(append.unwrap().records.len(), 1),
                    }
                    drop(drain);
                    owner.close().await;
                    Ok(())
                })
                .await
                .expect("restore did not reach a decision");
            })
            .unwrap()
            .join()
            .unwrap();
    }
}
