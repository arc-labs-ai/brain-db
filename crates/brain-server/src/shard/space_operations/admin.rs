//! Operator writes to one exact space: restoring a soft-forgotten memory and
//! requeueing memories for derivation.
//!
//! Each names its space by `(namespace, space)` and reaches no other: a
//! namespace, space or memory this shard does not hold answers not found.
//! A write that changes the generation commits as a one-member space
//! transaction, synced to the WAL before it applies and before it answers,
//! and replay applies it again to the same end state.

use std::sync::Arc;
use std::time::Duration;

use brain_core::{MemoryId, MemoryKind, NamespaceId, RequestId, SpaceId, TxnId};
use brain_metadata::tables::memory::{flags, MemoryMetadata, MEMORIES_TABLE};
use brain_metadata::{
    preview_space_derivation_requeue, DerivationRequeueOutcome, GenerationRootKeys, RowScope,
};
use brain_ops::index::text_indexer::LexicalChange;
use brain_ops::{AdminRestoreOutcome, OpError};
use brain_planner::executor::ResidentSpaceUse;
use brain_storage::wal::payload::{
    DerivationRequeuePayload, DerivationRequeueSelector, RestorePayload, SpaceTransactionOperation,
    SpaceTransactionPayload,
};
use brain_storage::wal::WalRecord;
use brain_storage::SpaceIdentity;
use redb::ReadableTable;
use uuid::Uuid;

use super::{
    custody_refusal, now_unix_nanos, owner_busy, owner_serves, take_ready, unavailable,
    use_refusal, PendingSpaceTransaction, ReadySpace, ResidentState, SettledTransaction,
    SpaceOperations, SpaceOwner, TransactionSettlement,
};

/// How long an operator write waits, in total, for an owner that is busy
/// committing another write or a space whose admission lanes are full.
const BUSY_ATTEMPTS: u32 = 500;
const BUSY_BACKOFF: Duration = Duration::from_millis(10);

const RESTORE_DOMAIN: &[u8] = b"brain:space-admin-restore:v1";
const REQUEUE_DOMAIN: &[u8] = b"brain:space-admin-requeue:v1";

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

/// An operator write either answers without a write or appends its record.
enum AdminStage<T> {
    Answer(T),
    Append {
        record: WalRecord,
        admission: u64,
        namespace: NamespaceId,
        answer: T,
    },
}

impl SpaceOperations {
    /// Restore a soft-forgotten memory of `(namespace, space)` and revert the
    /// cascade its FORGET applied. A hard-forgotten memory, one forgotten
    /// longer ago than the FORGET grace, or one with no tombstone time stays
    /// forgotten; an active memory is left as it is.
    pub async fn restore_memory(
        self: Arc<Self>,
        namespace: String,
        space: SpaceId,
        memory_id: MemoryId,
    ) -> Result<AdminRestoreOutcome, OpError> {
        let staged = self
            .blocking_admin(move |owner| owner.stage_restore(&namespace, space, memory_id))
            .await?;
        let (record, admission, namespace, answer) = match staged {
            AdminStage::Answer(answer) => return Ok(answer),
            AdminStage::Append {
                record,
                admission,
                namespace,
                answer,
            } => (record, admission, namespace, answer),
        };
        self.settle_admin(record, admission).await?;
        match self
            .blocking_admin(move |owner| owner.restored_document(namespace, space, memory_id))
            .await
        {
            Ok(Some(change)) => self.lexical.publish_all(vec![change], None).await,
            Ok(None) => {}
            Err(error) => {
                tracing::warn!(
                    error = %error,
                    space = %space.0,
                    "restored memory was not re-indexed for keyword recall"
                );
            }
        }
        Ok(answer)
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
        let staged = self
            .blocking_admin(move |owner| owner.stage_requeue(&namespace, space, selector))
            .await?;
        match staged {
            AdminStage::Answer(answer) => Ok(answer),
            AdminStage::Append {
                record,
                admission,
                answer,
                ..
            } => {
                self.settle_admin(record, admission).await?;
                Ok(answer)
            }
        }
    }

    /// Run one blocking step of an operator write, waiting out an owner that
    /// is busy with another write and a space whose admission lanes are full.
    /// When the wait runs out, the last backpressure refusal is the answer.
    async fn blocking_admin<T: Send + 'static>(
        self: &Arc<Self>,
        step: impl Fn(&SpaceOperations) -> Result<T, OpError> + Send + Sync + 'static,
    ) -> Result<T, OpError> {
        let step = Arc::new(step);
        let mut refusal = owner_busy();
        for _ in 0..BUSY_ATTEMPTS {
            let owner = Arc::clone(self);
            let attempt = Arc::clone(&step);
            match glommio::executor()
                .spawn_blocking(move || attempt(&owner))
                .await
            {
                Err(busy @ (OpError::Overloaded(_) | OpError::SpaceWriteBackpressure { .. })) => {
                    refusal = busy;
                    glommio::timer::sleep(BUSY_BACKOFF).await;
                }
                other => return other,
            }
        }
        Err(refusal)
    }

    async fn settle_admin(
        self: &Arc<Self>,
        record: WalRecord,
        admission: u64,
    ) -> Result<(), OpError> {
        match self.append_space_transaction(record, admission).await? {
            SettledTransaction::Admin => Ok(()),
            SettledTransaction::Scoped(_) | SettledTransaction::Single(_) => Err(
                OpError::Internal("operator write settled as a client operation".into()),
            ),
        }
    }

    fn stage_restore(
        &self,
        namespace: &str,
        space: SpaceId,
        memory_id: MemoryId,
    ) -> Result<AdminStage<AdminRestoreOutcome>, OpError> {
        let mut owner = self.owner.try_lock().ok_or_else(owner_busy)?;
        owner_serves(&owner)?;
        let Some(namespace) = self.admin_namespace(namespace)? else {
            return Ok(AdminStage::Answer(AdminRestoreOutcome::NotFound));
        };
        if memory_id.namespace() != namespace {
            return Ok(AdminStage::Answer(AdminRestoreOutcome::NotFound));
        }
        let Some(ready) = self.admin_ready(&mut owner, namespace, space)? else {
            return Ok(AdminStage::Answer(AdminRestoreOutcome::NotFound));
        };
        let identity = ready.resident.identity();
        let operation = ready.resident.try_acquire(identity).map_err(use_refusal)?;
        let row = space_memory_row(&operation, memory_id)?;
        let now = now_unix_nanos()?;
        let grace =
            u64::try_from(brain_metadata::cascade::FORGET_GRACE.as_nanos()).unwrap_or(u64::MAX);
        let outcome = restore_outcome(row.as_ref(), now, grace);
        if outcome != AdminRestoreOutcome::Restored {
            return Ok(AdminStage::Answer(outcome));
        }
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
        let (record, admission) = stage_admin_member(&mut owner, operation, identity, now, member)?;
        Ok(AdminStage::Append {
            record,
            admission,
            namespace,
            answer: outcome,
        })
    }

    fn stage_requeue(
        &self,
        namespace: &str,
        space: SpaceId,
        selector: DerivationRequeueSelector,
    ) -> Result<AdminStage<SpaceRequeueOutcome>, OpError> {
        let mut owner = self.owner.try_lock().ok_or_else(owner_busy)?;
        owner_serves(&owner)?;
        let Some(namespace) = self.admin_namespace(namespace)? else {
            return Ok(AdminStage::Answer(SpaceRequeueOutcome::NotFound));
        };
        if let DerivationRequeueSelector::Memory(memory_id) = selector {
            if memory_id.namespace() != namespace {
                return Ok(AdminStage::Answer(SpaceRequeueOutcome::NotFound));
            }
        }
        let Some(ready) = self.admin_ready(&mut owner, namespace, space)? else {
            return Ok(AdminStage::Answer(SpaceRequeueOutcome::NotFound));
        };
        let identity = ready.resident.identity();
        let operation = ready.resident.try_acquire(identity).map_err(use_refusal)?;
        let preview = operation.with_scoped_snapshot(unavailable, |txn, scope| {
            preview_space_derivation_requeue(txn, scope, selector).map_err(unavailable)
        })?;
        let selected = match preview {
            DerivationRequeueOutcome::MemoryNotFound => {
                return Ok(AdminStage::Answer(SpaceRequeueOutcome::NotFound));
            }
            DerivationRequeueOutcome::Selected(selected) => selected,
        };
        let answer = SpaceRequeueOutcome::Requeued(SpaceRequeueReport {
            queued: selected.queued,
            skipped: selected.skipped,
        });
        if selected.queued > 0 {
            self.mark_derivation_pending(&mut owner.derivation, namespace, space)?;
        }
        if selected.newly_queued.is_empty() {
            return Ok(AdminStage::Answer(answer));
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
        let (record, admission) = stage_admin_member(&mut owner, operation, identity, now, member)?;
        Ok(AdminStage::Append {
            record,
            admission,
            namespace,
            answer,
        })
    }

    /// The keyword-index document of a memory restored in `(namespace, space)`.
    fn restored_document(
        &self,
        namespace: NamespaceId,
        space: SpaceId,
        memory_id: MemoryId,
    ) -> Result<Option<LexicalChange>, OpError> {
        let mut owner = self.owner.try_lock().ok_or_else(owner_busy)?;
        owner_serves(&owner)?;
        let ready = self.ready_for(&mut owner, namespace, space)?;
        let identity = ready.resident.identity();
        let operation = ready.resident.try_acquire(identity).map_err(use_refusal)?;
        let binding = ready.binding;
        let content = ready
            .custody
            .write(|keystore, ring| {
                let root = GenerationRootKeys::new(identity, keystore, ring)?;
                let keys = root.entity_keys(binding)?;
                Ok(operation.memory_content_get(memory_id, &keys))
            })
            .map_err(custody_refusal)?;
        let Some((row, Some(text), _)) = content.map_err(unavailable)? else {
            return Ok(None);
        };
        Ok(Some(LexicalChange::memory_written(
            memory_id,
            space,
            text,
            row.kind().unwrap_or(MemoryKind::Episodic),
            row.created_at_unix_nanos,
            row.session(),
        )))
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

    /// The ready generation of `(namespace, space)`, or `None` when the space
    /// was never created here.
    fn admin_ready<'a>(
        &self,
        owner: &'a mut SpaceOwner,
        namespace: NamespaceId,
        space: SpaceId,
    ) -> Result<Option<&'a mut ReadySpace>, OpError> {
        match self.ready_for(owner, namespace, space) {
            Ok(ready) => Ok(Some(ready)),
            Err(OpError::NotFound { .. }) => Ok(None),
            Err(error) => Err(error),
        }
    }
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

/// Stage a one-member operator transaction on the ready generation. The
/// owner stays pending until the record's WAL disposition settles it.
fn stage_admin_member(
    owner: &mut SpaceOwner,
    operation: ResidentSpaceUse,
    identity: SpaceIdentity,
    at_unix_nanos: u64,
    member: SpaceTransactionOperation,
) -> Result<(WalRecord, u64), OpError> {
    let transaction_id = TxnId(Uuid::now_v7());
    let payload =
        SpaceTransactionPayload::new_group(identity, transaction_id, at_unix_nanos, vec![member])
            .map_err(unavailable)?;
    let admission = owner
        .last_admission
        .checked_add(1)
        .ok_or_else(|| OpError::PermanentFault("space admission sequence exhausted".into()))?;
    let record = payload.wal_record();
    let ready = take_ready(&mut owner.state);
    owner.last_admission = admission;
    owner.state = ResidentState::PendingTransaction(Box::new(PendingSpaceTransaction {
        operation,
        keys: None,
        payload,
        ready,
        admission,
        transaction_id: *transaction_id.0.as_bytes(),
        settlement: TransactionSettlement::Admin,
        lexical: Vec::new(),
    }));
    Ok((record, admission))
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
