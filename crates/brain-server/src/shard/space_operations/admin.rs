//! Restore, manual requeue and schema rebuild writes to one exact space.
//!
//! Each names its space by `(namespace, space)` and reaches no other: a
//! namespace, space or memory this shard does not hold answers not found.
//! A write that changes the generation commits as a one-member space
//! transaction, synced to the WAL before it applies and before it answers,
//! and replay applies it again to the same end state.

use std::sync::Arc;
use std::time::Instant;

use brain_core::{MemoryId, MemoryKind, NamespaceId, RequestId, SpaceId, TxnId};
use brain_metadata::space_schema::{SchemaRebuildError, SchemaRebuildState, SchemaScan};
use brain_metadata::tables::memory::{flags, MemoryMetadata, MEMORIES_TABLE};
use brain_metadata::{preview_space_derivation_requeue, DerivationRequeueOutcome, RowScope};
use brain_ops::index::text_indexer::LexicalChange;
use brain_ops::writer::WalSinkError;
use brain_ops::{AdminRestoreOutcome, OpError};
use brain_planner::executor::ResidentSpaceUse;
use brain_storage::wal::payload::{
    DerivationRequeuePayload, DerivationRequeueSelector, RestorePayload, SchemaPage,
    SchemaPageNext, SpaceTransactionOperation, SpaceTransactionPayload,
};
use brain_storage::wal::Lsn;
use brain_storage::SpaceIdentity;
use redb::ReadableTable;
use uuid::Uuid;

use super::errors::use_refusal;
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

impl SpaceOperations {
    /// Restore a soft-forgotten memory of `(namespace, space)` and revert the
    /// cascade its FORGET applied. A hard-forgotten memory, one forgotten
    /// longer ago than the FORGET grace, or one with no tombstone time stays
    /// forgotten; an active memory is left as it is. The restored memory is
    /// re-indexed for keyword recall once its record applies.
    pub async fn restore_memory(
        self: Arc<Self>,
        namespace: String,
        space: SpaceId,
        memory_id: MemoryId,
    ) -> Result<AdminRestoreOutcome, OpError> {
        let Some(key) = self.admin_key(namespace, space).await? else {
            return Ok(AdminRestoreOutcome::NotFound);
        };
        if memory_id.namespace() != key.namespace() {
            return Ok(AdminRestoreOutcome::NotFound);
        }
        match self
            .submit(key, RestoreWrite { memory_id }, JobClass::Foreground, None)
            .await
        {
            Err(OpError::NotFound { what: "space", .. }) => Ok(AdminRestoreOutcome::NotFound),
            answer => answer,
        }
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
        let namespace = glommio::executor()
            .spawn_blocking(move || operations.admin_namespace(&name))
            .await?;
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
        let row = space_memory_row(ctx.records(), memory_id)?;
        let now = now_unix_nanos()?;
        let grace =
            u64::try_from(brain_metadata::cascade::FORGET_GRACE.as_nanos()).unwrap_or(u64::MAX);
        let outcome = restore_outcome(row.as_ref(), now, grace);
        if outcome != AdminRestoreOutcome::Restored {
            return Ok(Stage::Answer(Ok(outcome)));
        }
        ctx.mark_links()?;
        let member = SpaceTransactionOperation::restore(
            RestorePayload {
                memory_id,
                request_id: RequestId(Uuid::now_v7()),
                space_id: space,
                namespace_id: namespace,
            },
            request_hash(RESTORE_DOMAIN, namespace, space, &memory_id.to_be_bytes()),
            now,
        )
        .map_err(unavailable)?;
        let transaction = admin_transaction(ctx.identity(), now, member)?;
        Ok(Stage::Append {
            record: transaction.wal_record(),
            pending: PendingRestore {
                transaction: PendingTransaction::admin(transaction),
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
        if let Effect::Applied { lexical, .. } = &mut effect {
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
    let speaker = row
        .open_creator(Some(ctx.keys()), &text)
        .map_err(unavailable)?;
    Ok(Some(LexicalChange::memory_written(
        memory_id,
        ctx.identity().space(),
        text,
        speaker,
        row.kind().unwrap_or(MemoryKind::Episodic),
        row.ingested_at,
        row.session(),
    )))
}

/// What restoring `row` answers at `now` under a FORGET grace of `grace`
/// nanoseconds. A forgotten memory with no tombstone time cannot prove it is
/// inside the grace period, so it stays forgotten as past grace.
fn restore_outcome(row: Option<&MemoryMetadata>, now: u64, grace: u64) -> AdminRestoreOutcome {
    match row {
        None => AdminRestoreOutcome::NotFound,
        Some(row) if row.flags & flags::HARD_FORGOTTEN != 0 => AdminRestoreOutcome::HardForgotten,
        Some(row) if row.is_active() => AdminRestoreOutcome::AlreadyActive,
        Some(row)
            if row
                .tombstoned_at_unix_nanos
                .is_none_or(|at| now.saturating_sub(at) > grace) =>
        {
            AdminRestoreOutcome::PastGrace
        }
        Some(_) => AdminRestoreOutcome::Restored,
    }
}

/// The memory's row in this generation, whatever its lifecycle, or `None`
/// when the space does not hold it.
fn space_memory_row(
    operation: &ResidentSpaceUse,
    memory_id: MemoryId,
) -> Result<Option<MemoryMetadata>, OpError> {
    operation.with_scoped_snapshot(unavailable, |txn, scope| {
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
    })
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
    use brain_core::{MemoryId, MemoryKind, NamespaceId, SessionId, SpaceId, TrustTier};
    use brain_metadata::tables::memory::{flags, MemoryMetadata};
    use brain_ops::AdminRestoreOutcome;

    use super::restore_outcome;

    const NOW: u64 = 1_000_000;
    const GRACE: u64 = 100;

    fn forgotten(tombstoned_at: Option<u64>) -> MemoryMetadata {
        let mut row = MemoryMetadata::new_active(
            MemoryId::pack(1, 1, 1),
            NamespaceId(1),
            SpaceId::from([5; 16]),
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
    fn restore_refuses_a_forgotten_memory_without_a_tombstone_time_as_past_grace() {
        assert_eq!(
            restore_outcome(Some(&forgotten(None)), NOW, GRACE),
            AdminRestoreOutcome::PastGrace
        );
        assert_eq!(
            restore_outcome(Some(&forgotten(Some(NOW - GRACE))), NOW, GRACE),
            AdminRestoreOutcome::Restored
        );
        assert_eq!(
            restore_outcome(Some(&forgotten(Some(NOW - GRACE - 1))), NOW, GRACE),
            AdminRestoreOutcome::PastGrace
        );
    }
}
