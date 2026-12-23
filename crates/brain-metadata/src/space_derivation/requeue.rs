//! Putting a space's memories back on its derivation queue.
//!
//! A requeue selects memories of one space and queues each one that is
//! active and has no committed extraction receipt. A memory already derived
//! keeps its receipt and is skipped: its derivation stays the one recorded.
//! A memory already on the queue stays there once. Selection reads the
//! generation as it stands, so the same requeue at the same LSN selects the
//! same memories. A queue entry leaves the source revision and its memory and
//! segment `created_at` values intact. Each attempt reads that source under
//! the active schema.

use std::num::NonZeroUsize;

use std::ops::Bound::{Excluded, Included, Unbounded};

use brain_core::MemoryId;
use brain_storage::wal::payload::{
    BackfillMode, BackfillPayload, DerivationRequeueSelector, SchemaPage, SchemaPageError,
    SchemaPageNext, SchemaPageSource, MAX_SCHEMA_PAGE_ROWS,
};
use brain_storage::SpaceIdentity;
use redb::{ReadTransaction, ReadableTable, TableDefinition, WriteTransaction};

use super::{memory_obligation, DerivationOrigin, FAILED_MEMORY_WRITES, MEMORY_WRITES, RECEIPTS};
use crate::space_settlement::{
    apply_transition, OperationKey, ProgressChange, Stage, Transition, WriteKey,
};

use crate::extraction::queue::{extraction_queue_enqueue, ExtractionQueueError};
use crate::space_schema::{SchemaRebuildError, SchemaRebuildState, SchemaScan};
use crate::tables::extraction_queue::EXTRACTION_QUEUE_TABLE;
use crate::tables::extractor_audit::{pipeline_status, EXTRACTOR_PIPELINE_AUDIT_TABLE};
use crate::tables::memory::{MemoryMetadata, MEMORIES_BY_SCOPE_TABLE, MEMORIES_TABLE};
use crate::tables::scope::RowScope;
use crate::tables::worker_checkpoints::{
    self, CheckpointSubject, WorkerCheckpointRow, WORKER_CHECKPOINTS_TABLE,
};
use crate::tables::SPACE_ASSERTION_SETS_TABLE;
use crate::MetadataDb;

const REEXTRACTION_WRITES: TableDefinition<[u8; 16], u64> =
    TableDefinition::new("__space_reextraction_writes");

pub const BACKFILL_WORKER_ID: &str = "backfill";
pub const BACKFILL_DRY_RUN_WORKER_ID: &str = "backfill.dry_run";
pub const MAX_BACKFILL_ATTEMPTS: u32 = 3;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BackfillPairs {
    pub completed: u64,
    pub failed: u64,
    pub skipped: u64,
}

impl BackfillPairs {
    fn record_visit(&mut self, pairs: u64, completed: bool) {
        if completed {
            self.completed += pairs;
        } else {
            self.skipped += pairs;
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BackfillVisit {
    pub memory_id: MemoryId,
    pub pairs: BackfillPairs,
    pub writes: bool,
}

fn backfill_worker_id(mode: BackfillMode) -> &'static str {
    match mode {
        BackfillMode::Live => BACKFILL_WORKER_ID,
        BackfillMode::DryRun => BACKFILL_DRY_RUN_WORKER_ID,
    }
}

fn classify_backfill_pairs(
    checkpoints: Option<&impl ReadableTable<(&'static str, &'static [u8]), WorkerCheckpointRow>>,
    worker_id: &'static str,
    memory: [u8; 16],
    extractor_ids: &[u32],
    mut on_pending: impl FnMut(CheckpointSubject),
) -> Result<BackfillPairs, DerivationRequeueError> {
    let mut pairs = BackfillPairs::default();
    for &extractor_id in extractor_ids {
        let subject = CheckpointSubject::MemoryExtractor {
            memory,
            extractor_id,
        };
        let existing = match checkpoints {
            Some(table) => table
                .get((worker_id, subject.encode().as_slice()))?
                .map(|row| row.value()),
            None => None,
        };
        match existing {
            Some(row) if row.is_completed() => pairs.skipped += 1,
            Some(row) if row.is_failed() && row.attempts >= MAX_BACKFILL_ATTEMPTS => {
                pairs.failed += 1;
            }
            _ => on_pending(subject),
        }
    }
    Ok(pairs)
}

/// What a requeue selected.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DerivationRequeue {
    /// Selected memories on the queue once the requeue commits.
    pub queued: u64,
    /// Selected memories not queued: forgotten, or already derived.
    pub skipped: u64,
    /// The queued memories that were not on the queue before.
    pub newly_queued: Vec<MemoryId>,
    memory: Option<MemoryReextract>,
}

impl DerivationRequeue {
    /// Per-memory classification for a single-memory selector.
    pub fn memory(&self) -> Option<MemoryReextract> {
        self.memory
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoryReextract {
    Forgotten,
    AlreadyExtracted { write_lsn: u64 },
    Queued { write_lsn: u64 },
    Ready,
}

impl MemoryReextract {
    #[cfg(target_os = "linux")]
    pub fn admin_response(
        self,
        memory_id: MemoryId,
    ) -> Option<crate::space_txn_receipt::SpaceAdminResponse> {
        use crate::space_txn_receipt::SpaceAdminResponse;

        match self {
            Self::Queued { write_lsn } => Some(SpaceAdminResponse::Queued {
                memory_id,
                write_lsn,
            }),
            Self::AlreadyExtracted { write_lsn } => Some(SpaceAdminResponse::AlreadyExtracted {
                memory_id,
                write_lsn,
            }),
            Self::Forgotten | Self::Ready => None,
        }
    }

    pub fn is_forgotten(self) -> bool {
        self == Self::Forgotten
    }

    pub fn is_queued(self) -> bool {
        matches!(self, Self::Queued { .. })
    }

    pub fn write_lsn(self) -> Option<u64> {
        match self {
            Self::AlreadyExtracted { write_lsn } | Self::Queued { write_lsn } => Some(write_lsn),
            Self::Forgotten | Self::Ready => None,
        }
    }
}

/// A requeue either names memories of the space or a memory it does not hold.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DerivationRequeueOutcome {
    /// A single-memory selector named a memory this space does not hold.
    MemoryNotFound,
    Selected(DerivationRequeue),
}

#[derive(Debug, thiserror::Error)]
pub enum DerivationRequeueError {
    #[error("redb storage: {0}")]
    Storage(#[from] redb::StorageError),
    #[error("redb table: {0}")]
    Table(#[from] redb::TableError),
    #[error("extraction queue: {0}")]
    Queue(#[from] ExtractionQueueError),
    #[error(transparent)]
    Settlement(#[from] crate::SettlementError),
    #[error("backfill checkpoint: {0}")]
    Checkpoint(#[from] redb::Error),
}

#[derive(Debug, thiserror::Error)]
pub enum SchemaPageRequeueError {
    #[error(transparent)]
    Rebuild(#[from] SchemaRebuildError),
    #[error(transparent)]
    Page(#[from] SchemaPageError),
}

/// Examines a bounded slice of the active target's exact-space memory index.
pub fn preview_schema_page(
    txn: &ReadTransaction,
    scope: RowScope,
    identity: SpaceIdentity,
    limit: NonZeroUsize,
) -> Result<Option<SchemaPage>, SchemaPageRequeueError> {
    let Some(state) = SchemaRebuildState::load_for_owner(txn, identity, scope)? else {
        return Ok(None);
    };
    let SchemaScan::Scanning {
        upper,
        cutoff_lsn,
        after,
    } = state.scan()
    else {
        return Ok(None);
    };
    let memories = txn
        .open_table(MEMORIES_TABLE)
        .map_err(SchemaRebuildError::from)?;
    let members = txn
        .open_table(MEMORIES_BY_SCOPE_TABLE)
        .map_err(SchemaRebuildError::from)?;
    let sets = txn
        .open_table(SPACE_ASSERTION_SETS_TABLE)
        .map_err(SchemaRebuildError::from)?;
    let limit = limit.get().min(MAX_SCHEMA_PAGE_ROWS);
    let key = |id: MemoryId| (scope.namespace_id, scope.space_id_bytes, id.to_be_bytes());
    let low = after.map_or_else(|| Included(key(MemoryId::NULL)), |id| Excluded(key(id)));
    let mut last = None;
    let mut examined = 0;
    let mut selected = Vec::new();
    for entry in members
        .range((low, Included(key(upper))))
        .map_err(SchemaRebuildError::from)?
        .take(limit)
    {
        let (member, _) = entry.map_err(SchemaRebuildError::from)?;
        let memory_id = MemoryId::from_be_bytes(member.value().2);
        last = Some(memory_id);
        examined += 1;
        if let Some(row) = schema_page_source(&memories, &sets, scope, memory_id, cutoff_lsn.raw())?
        {
            selected.push(SchemaPageSource {
                memory_id,
                source_revision: row.encoded_at_lsn,
            });
        }
    }
    let next = match last {
        Some(last) if examined as usize == limit && last < upper => SchemaPageNext::After(last),
        _ => SchemaPageNext::Exhausted,
    };
    Ok(Some(SchemaPage::new(
        identity,
        scope.namespace(),
        state.target(),
        upper,
        cutoff_lsn,
        after,
        next,
        examined,
        selected,
        limit,
    )?))
}

/// Commits the exact WAL selection and its cursor inside the owner's transaction.
pub fn apply_schema_page(
    txn: &WriteTransaction,
    page: &SchemaPage,
    now_unix_nanos: u64,
) -> Result<(), SchemaRebuildError> {
    let scope = RowScope::from_bytes(page.namespace().raw(), page.identity().space().into());
    let memories = txn.open_table(MEMORIES_TABLE)?;
    let sets = txn.open_table(SPACE_ASSERTION_SETS_TABLE)?;
    SchemaRebuildState::apply_page(txn, page, now_unix_nanos, |source| {
        Ok(schema_page_source(
            &memories,
            &sets,
            scope,
            source.memory_id,
            page.cutoff_lsn().raw(),
        )?
        .is_some_and(|row| row.encoded_at_lsn == source.source_revision))
    })
}

fn schema_page_source(
    memories: &impl ReadableTable<[u8; 16], MemoryMetadata>,
    sets: &impl ReadableTable<[u8; 16], (u64, &'static [u8])>,
    scope: RowScope,
    memory: MemoryId,
    cutoff: u64,
) -> Result<Option<MemoryMetadata>, SchemaRebuildError> {
    let key = memory.to_be_bytes();
    let Some(row) = memories.get(key)?.map(|row| row.value()).filter(|row| {
        row.memory_id_bytes == key
            && owned_by(row, scope)
            && is_live(row)
            && (1..=cutoff).contains(&row.encoded_at_lsn)
    }) else {
        return Ok(None);
    };
    // Publication after the cutoff already used the active target.
    if sets.get(key)?.is_some_and(|set| set.value().0 > cutoff) {
        return Ok(None);
    }
    Ok(Some(row))
}

/// What [`apply_space_derivation_requeue`] would queue, read without writing.
///
/// # Errors
/// Storage errors.
pub fn preview_space_derivation_requeue(
    txn: &ReadTransaction,
    scope: RowScope,
    selector: DerivationRequeueSelector,
) -> Result<DerivationRequeueOutcome, DerivationRequeueError> {
    let memories = match txn.open_table(MEMORIES_TABLE) {
        Ok(table) => table,
        Err(redb::TableError::TableDoesNotExist(_)) => {
            return Ok(empty_selection(selector));
        }
        Err(error) => return Err(error.into()),
    };
    let members = optional(txn.open_table(MEMORIES_BY_SCOPE_TABLE))?;
    let queue = optional(txn.open_table(EXTRACTION_QUEUE_TABLE))?;
    let receipts = optional(txn.open_table(RECEIPTS))?;
    select(&memories, members.as_ref(), scope, selector, |row| {
        let key = row.memory_id_bytes;
        let memory_id = MemoryId::from_be_bytes(key);
        let receipt = receipts
            .as_ref()
            .map(|table| table.get(DerivationOrigin::Extraction { memory_id }.key()))
            .transpose()?
            .flatten();
        let receipt_lsn = receipt
            .as_ref()
            .map(|row| receipt_position(row.value()))
            .transpose()?;
        let queued = queue
            .as_ref()
            .map(|table| table.get(key))
            .transpose()?
            .flatten()
            .is_some();
        Ok(classify(
            row,
            receipt_lsn,
            queued.then_some(row.encoded_at_lsn),
        ))
    })
}

/// Queue the memories `selector` names in `scope`, at `now_unix_nanos`,
/// inside the requeue's own write transaction.
///
/// # Errors
/// Storage errors.
pub fn apply_space_derivation_requeue(
    txn: &WriteTransaction,
    scope: RowScope,
    selector: DerivationRequeueSelector,
    now_unix_nanos: u64,
) -> Result<DerivationRequeueOutcome, DerivationRequeueError> {
    let outcome = {
        let memories = txn.open_table(MEMORIES_TABLE)?;
        let members = txn.open_table(MEMORIES_BY_SCOPE_TABLE)?;
        let queue = txn.open_table(EXTRACTION_QUEUE_TABLE)?;
        let receipts = txn.open_table(RECEIPTS)?;
        select(&memories, Some(&members), scope, selector, |row| {
            let key = row.memory_id_bytes;
            let origin = DerivationOrigin::Extraction {
                memory_id: MemoryId::from_be_bytes(key),
            };
            let receipt = receipts.get(origin.key())?;
            let receipt_lsn = receipt
                .as_ref()
                .map(|row| receipt_position(row.value()))
                .transpose()?;
            let queued = queue.get(key)?.is_some().then_some(row.encoded_at_lsn);
            Ok(classify(row, receipt_lsn, queued))
        })?
    };
    if let DerivationRequeueOutcome::Selected(selected) = &outcome {
        for memory_id in &selected.newly_queued {
            extraction_queue_enqueue(txn, *memory_id, now_unix_nanos)?;
        }
    }
    Ok(outcome)
}

fn receipt_position(bytes: &[u8]) -> Result<u64, DerivationRequeueError> {
    // The receipt's LSN follows its tag, identity, namespace, origin key,
    // request digest and body digest.
    const LSN_AT: usize = 4 + 16 + 16 + 16 + 4 + 17 + 32 + 32;
    if bytes.len() < super::RECEIPT_BASE_LEN || !bytes.starts_with(&super::RECEIPT_TAG) {
        return Err(crate::SettlementError::Inconsistent.into());
    }
    let position = bytes[LSN_AT..LSN_AT + std::mem::size_of::<u64>()]
        .try_into()
        .map_err(|_| crate::SettlementError::Inconsistent)?;
    Ok(u64::from_be_bytes(position))
}

fn forgotten(row: &MemoryMetadata) -> bool {
    !row.is_active() || row.is_hard_forgotten()
}

fn classify(row: &MemoryMetadata, extracted: Option<u64>, queued: Option<u64>) -> MemoryReextract {
    if forgotten(row) {
        MemoryReextract::Forgotten
    } else if let Some(write_lsn) = extracted {
        MemoryReextract::AlreadyExtracted { write_lsn }
    } else if let Some(write_lsn) = queued {
        MemoryReextract::Queued { write_lsn }
    } else {
        MemoryReextract::Ready
    }
}

impl MetadataDb {
    /// Classify a native re-extract from the owner's exact-space snapshot.
    pub fn preview_positioned_reextract(
        txn: &ReadTransaction,
        scope: RowScope,
        memory_id: MemoryId,
    ) -> Result<DerivationRequeueOutcome, DerivationRequeueError> {
        let key = memory_id.to_be_bytes();
        let Some(memories) = optional(txn.open_table(MEMORIES_TABLE))? else {
            return Ok(DerivationRequeueOutcome::MemoryNotFound);
        };
        let Some(row) = memories
            .get(key)?
            .map(|row| row.value())
            .filter(|row| owned_by(row, scope))
        else {
            return Ok(DerivationRequeueOutcome::MemoryNotFound);
        };
        if forgotten(&row) {
            return Ok(single_outcome(memory_id, MemoryReextract::Forgotten, false));
        }
        let failed = match optional(txn.open_table(FAILED_MEMORY_WRITES))? {
            Some(table) => table.get(key)?.is_some(),
            None => false,
        };
        let skipped = match WriteKey::for_memory(txn, memory_id)? {
            Some(root) => root.extraction_was_skipped(txn)?,
            None => false,
        };
        let extracted = match optional(txn.open_table(RECEIPTS))? {
            Some(table) if !failed && !skipped => table
                .get(DerivationOrigin::Extraction { memory_id }.key())?
                .map(|receipt| receipt_position(receipt.value()))
                .transpose()?,
            _ => None,
        };
        let queued = match optional(txn.open_table(EXTRACTION_QUEUE_TABLE))? {
            Some(table) => table.get(key)?.is_some(),
            None => false,
        };
        let queued_lsn = if queued {
            let writes = optional(txn.open_table(REEXTRACTION_WRITES))?;
            Some(match writes {
                Some(table) => table
                    .get(key)?
                    .map_or(row.encoded_at_lsn, |entry| entry.value()),
                None => row.encoded_at_lsn,
            })
        } else {
            None
        };
        let outcome = classify(&row, extracted, queued_lsn);
        Ok(single_outcome(
            memory_id,
            outcome,
            outcome == MemoryReextract::Ready,
        ))
    }

    /// Apply a single-space retry with the position of its synced WAL member.
    /// The caller commits the transaction with the re-extracted event.
    pub fn apply_positioned_reextract(
        txn: &WriteTransaction,
        scope: RowScope,
        memory_id: MemoryId,
        operation: WriteKey,
        now_unix_nanos: u64,
    ) -> Result<DerivationRequeueOutcome, DerivationRequeueError> {
        let key = memory_id.to_be_bytes();
        let Some(row) = txn
            .open_table(MEMORIES_TABLE)?
            .get(key)?
            .map(|row| row.value())
            .filter(|row| owned_by(row, scope))
        else {
            return Ok(DerivationRequeueOutcome::MemoryNotFound);
        };
        if forgotten(&row) {
            return Ok(single_outcome(memory_id, MemoryReextract::Forgotten, false));
        }
        if operation.lsn() == 0 {
            return Err(crate::SettlementError::Invalid("invalid re-extraction LSN").into());
        }
        let origin = DerivationOrigin::Extraction { memory_id };
        let mut receipts = txn.open_table(RECEIPTS)?;
        let mut failed = txn.open_table(FAILED_MEMORY_WRITES)?;
        let failed_root = failed.get(key)?.map(|root| {
            let (lsn, member) = root.value();
            WriteKey::new(lsn, member)
        });
        let active_root = super::active_memory_write_root(txn, memory_id)?;
        let skipped_root = match active_root {
            Some(root) if root.extraction_skipped(txn)? => Some(root),
            _ => None,
        };
        let repair = failed_root.or(skipped_root);
        let extracted = if repair.is_none() {
            receipts
                .get(origin.key())?
                .map(|receipt| receipt_position(receipt.value()))
                .transpose()?
        } else {
            None
        };
        let mut writes = txn.open_table(REEXTRACTION_WRITES)?;
        let queued = if txn.open_table(EXTRACTION_QUEUE_TABLE)?.get(key)?.is_some() {
            Some(
                writes
                    .get(key)?
                    .map_or(row.encoded_at_lsn, |pos| pos.value()),
            )
        } else {
            None
        };
        let mut outcome = classify(&row, extracted, queued);
        let newly_queued = outcome == MemoryReextract::Ready;
        if newly_queued {
            if let Some(root) = repair {
                apply_transition(
                    txn,
                    Transition::new(
                        OperationKey::wal_member(operation),
                        root,
                        ProgressChange::Repair {
                            obligations: vec![memory_obligation(
                                root,
                                memory_id,
                                Stage::Extraction,
                            )],
                        },
                    )
                    .with_event_time(now_unix_nanos),
                )?;
                txn.open_table(MEMORY_WRITES)?
                    .insert(key, (root.lsn(), root.member()))?;
                failed.remove(key)?;
                receipts.remove(origin.key())?;
            }
            extraction_queue_enqueue(txn, memory_id, now_unix_nanos)?;
            writes.insert(key, operation.lsn())?;
            outcome = MemoryReextract::Queued {
                write_lsn: operation.lsn(),
            };
        }
        Ok(single_outcome(memory_id, outcome, newly_queued))
    }

    /// Project the result of visiting the next memory in this space.
    pub fn preview_backfill(
        rtxn: &ReadTransaction,
        scope: RowScope,
        after: Option<MemoryId>,
        last: MemoryId,
        extractor_ids: &[u32],
        mode: BackfillMode,
    ) -> Result<Option<BackfillVisit>, DerivationRequeueError> {
        if after.is_some_and(|after| after >= last) {
            return Ok(None);
        }
        let Some(memories) = optional(rtxn.open_table(MEMORIES_TABLE))? else {
            return Ok(None);
        };
        let start = after.map_or(Unbounded, |id| Excluded(id.to_be_bytes()));
        for entry in memories.range((start, Included(last.to_be_bytes())))? {
            let (key, row) = entry?;
            let row = row.value();
            if !owned_by(&row, scope) {
                continue;
            }
            let key = key.value();
            let checkpoints = optional(rtxn.open_table(WORKER_CHECKPOINTS_TABLE))?;
            let mut pending = 0;
            let mut pairs = classify_backfill_pairs(
                checkpoints.as_ref(),
                backfill_worker_id(mode),
                key,
                extractor_ids,
                |_| pending += 1,
            )?;
            pairs.record_visit(pending, mode == BackfillMode::DryRun || !forgotten(&row));
            return Ok(Some(BackfillVisit {
                memory_id: MemoryId::from_be_bytes(key),
                pairs,
                writes: pending != 0,
            }));
        }
        Ok(None)
    }

    /// Apply the queue admission and checkpoints in the caller's records transaction.
    pub fn apply_backfill(
        txn: &WriteTransaction,
        scope: RowScope,
        payload: &BackfillPayload,
        now_unix_nanos: u64,
    ) -> Result<BackfillPairs, DerivationRequeueError> {
        let worker_id = backfill_worker_id(payload.mode());
        let memory_id = payload.memory_id();
        let mut pending = Vec::new();
        let mut pairs = {
            let checkpoints = txn.open_table(WORKER_CHECKPOINTS_TABLE)?;
            classify_backfill_pairs(
                Some(&checkpoints),
                worker_id,
                memory_id.to_be_bytes(),
                payload.extractor_ids(),
                |subject| pending.push(subject),
            )?
        };
        if pending.is_empty() {
            return Ok(pairs);
        }
        let completed = payload.mode() == BackfillMode::DryRun
            || matches!(
                Self::apply_backfill_candidate(txn, scope, memory_id, now_unix_nanos)?,
                DerivationRequeueOutcome::Selected(selection) if selection.queued > 0
            );
        pairs.record_visit(pending.len() as u64, completed);
        for subject in pending {
            worker_checkpoints::mark_started(txn, worker_id, &subject, now_unix_nanos)?;
            worker_checkpoints::mark_completed(txn, worker_id, &subject, now_unix_nanos)?;
        }
        Ok(pairs)
    }

    /// Classify one backfill candidate and publish its trigger inside the
    /// caller's records transaction. The extractor decides whether
    /// to rerun candidates with a successful or partially successful audit.
    pub fn apply_backfill_candidate(
        txn: &WriteTransaction,
        scope: RowScope,
        memory_id: MemoryId,
        now_unix_nanos: u64,
    ) -> Result<DerivationRequeueOutcome, DerivationRequeueError> {
        let key = memory_id.to_be_bytes();
        let Some(row) = txn
            .open_table(MEMORIES_TABLE)?
            .get(key)?
            .map(|row| row.value())
            .filter(|row| owned_by(row, scope))
        else {
            return Ok(DerivationRequeueOutcome::MemoryNotFound);
        };
        if forgotten(&row) {
            return Ok(single_outcome(memory_id, MemoryReextract::Forgotten, false));
        }
        let queued = txn.open_table(EXTRACTION_QUEUE_TABLE)?.get(key)?.is_some();
        if !queued {
            let mut audit = txn.open_table(EXTRACTOR_PIPELINE_AUDIT_TABLE)?;
            let preserves_extraction = audit.get(key)?.is_some_and(|entry| {
                matches!(
                    entry.value().status,
                    pipeline_status::SUCCESS | pipeline_status::PARTIAL_FAILURE
                )
            });
            if !preserves_extraction {
                audit.remove(key)?;
            }
            extraction_queue_enqueue(txn, memory_id, now_unix_nanos)?;
        }
        Ok(single_outcome(
            memory_id,
            MemoryReextract::Queued {
                write_lsn: row.encoded_at_lsn,
            },
            !queued,
        ))
    }
}

fn single_outcome(
    memory_id: MemoryId,
    outcome: MemoryReextract,
    newly_queued: bool,
) -> DerivationRequeueOutcome {
    DerivationRequeueOutcome::Selected(DerivationRequeue {
        queued: u64::from(matches!(
            outcome,
            MemoryReextract::Queued { .. } | MemoryReextract::Ready
        )),
        skipped: u64::from(matches!(
            outcome,
            MemoryReextract::Forgotten | MemoryReextract::AlreadyExtracted { .. }
        )),
        newly_queued: if newly_queued {
            vec![memory_id]
        } else {
            Vec::new()
        },
        memory: Some(outcome),
    })
}

fn optional<T>(opened: Result<T, redb::TableError>) -> Result<Option<T>, DerivationRequeueError> {
    match opened {
        Ok(table) => Ok(Some(table)),
        Err(redb::TableError::TableDoesNotExist(_)) => Ok(None),
        Err(error) => Err(error.into()),
    }
}

fn owned_by(row: &MemoryMetadata, scope: RowScope) -> bool {
    RowScope::from_bytes(row.namespace_id, row.space_id_bytes) == scope
}

fn is_live(row: &MemoryMetadata) -> bool {
    row.is_active() && !row.is_hard_forgotten()
}

fn empty_selection(selector: DerivationRequeueSelector) -> DerivationRequeueOutcome {
    match selector {
        DerivationRequeueSelector::Memory(_) => DerivationRequeueOutcome::MemoryNotFound,
        DerivationRequeueSelector::CreatedSince { .. } | DerivationRequeueSelector::All => {
            DerivationRequeueOutcome::Selected(DerivationRequeue::default())
        }
    }
}

fn select(
    memories: &impl ReadableTable<[u8; 16], MemoryMetadata>,
    members: Option<&impl ReadableTable<(u32, [u8; 16], [u8; 16]), ()>>,
    scope: RowScope,
    selector: DerivationRequeueSelector,
    mut classify_row: impl FnMut(&MemoryMetadata) -> Result<MemoryReextract, DerivationRequeueError>,
) -> Result<DerivationRequeueOutcome, DerivationRequeueError> {
    let mut selected = DerivationRequeue::default();
    let mut consider = |row: &MemoryMetadata| -> Result<(), DerivationRequeueError> {
        let outcome = classify_row(row)?;
        if matches!(selector, DerivationRequeueSelector::Memory(_)) {
            selected.memory = Some(outcome);
        }
        match outcome {
            MemoryReextract::Forgotten | MemoryReextract::AlreadyExtracted { .. } => {
                selected.skipped += 1;
            }
            MemoryReextract::Queued { .. } => selected.queued += 1,
            MemoryReextract::Ready => {
                selected
                    .newly_queued
                    .push(MemoryId::from_be_bytes(row.memory_id_bytes));
                selected.queued += 1;
            }
        }
        Ok(())
    };
    match selector {
        DerivationRequeueSelector::Memory(memory_id) => {
            let Some(row) = memories
                .get(memory_id.to_be_bytes())?
                .map(|guard| guard.value())
                .filter(|row| owned_by(row, scope))
            else {
                return Ok(DerivationRequeueOutcome::MemoryNotFound);
            };
            consider(&row)?;
        }
        DerivationRequeueSelector::CreatedSince { .. } | DerivationRequeueSelector::All => {
            let ingested_since = match selector {
                DerivationRequeueSelector::CreatedSince { unix_nanos } => unix_nanos,
                _ => 0,
            };
            let Some(members) = members else {
                return Ok(DerivationRequeueOutcome::Selected(selected));
            };
            let lo = (scope.namespace_id, scope.space_id_bytes, [0u8; 16]);
            let hi = (scope.namespace_id, scope.space_id_bytes, [0xFFu8; 16]);
            for entry in members.range(lo..=hi)? {
                let (key, _) = entry?;
                let Some(row) = memories.get(key.value().2)?.map(|guard| guard.value()) else {
                    continue;
                };
                if !owned_by(&row, scope) || row.ingested_at < ingested_since {
                    continue;
                }
                consider(&row)?;
            }
        }
    }
    Ok(DerivationRequeueOutcome::Selected(selected))
}

#[cfg(all(test, not(miri)))]
mod tests {
    use brain_core::{MemoryKind, NamespaceId, SessionId, TrustTier};
    use brain_storage::wal::payload::DerivationRequeueSelector as Selector;

    use super::*;
    use crate::tables::memory::{flags, memory_scope_index_put};
    use crate::MetadataDb;

    fn scope() -> RowScope {
        RowScope::from_bytes(7, [0xAB; 16])
    }

    fn seed(db: &MetadataDb, slot: u64, ingested_at: u64, active: bool) -> MemoryId {
        let id = MemoryId::pack(7, slot, 1);
        let mut row = MemoryMetadata::new_active(
            id,
            NamespaceId::from(7),
            scope().space(),
            SessionId::DEFAULT,
            slot,
            1,
            None,
            TrustTier::Observed,
            MemoryKind::Episodic,
            [0; 16],
            0.5,
            0,
            ingested_at,
        );
        if !active {
            row.flags &= !flags::ACTIVE;
        }
        let txn = db.write_txn().unwrap();
        txn.open_table(MEMORIES_TABLE)
            .unwrap()
            .insert(&id.to_be_bytes(), &row)
            .unwrap();
        memory_scope_index_put(&txn, 7, scope().space_id_bytes, id.to_be_bytes()).unwrap();
        txn.commit().unwrap();
        id
    }

    fn requeue(db: &MetadataDb, selector: Selector) -> DerivationRequeueOutcome {
        let preview =
            preview_space_derivation_requeue(&db.read_txn().unwrap(), scope(), selector).unwrap();
        let txn = db.write_txn().unwrap();
        let applied = apply_space_derivation_requeue(&txn, scope(), selector, 99).unwrap();
        txn.commit().unwrap();
        assert_eq!(
            preview, applied,
            "the preview decides what the apply writes"
        );
        applied
    }

    fn queued(db: &MetadataDb) -> Vec<MemoryId> {
        let txn = db.read_txn().unwrap();
        crate::extraction::queue::extraction_queue_drain(&txn, 100)
            .unwrap()
            .into_iter()
            .map(|(id, _)| id)
            .collect()
    }

    #[test]
    fn requeue_queues_active_underived_memories_once() {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("generation.redb")).unwrap();
        let early = seed(&db, 1, 10, true);
        let late = seed(&db, 2, 20, true);
        let forgotten = seed(&db, 3, 30, false);

        let DerivationRequeueOutcome::Selected(all) = requeue(&db, Selector::All) else {
            panic!("a space-wide requeue selects");
        };
        assert_eq!((all.queued, all.skipped), (2, 1));
        assert_eq!(all.newly_queued, vec![early, late]);
        assert_eq!(queued(&db), vec![early, late]);

        let DerivationRequeueOutcome::Selected(again) = requeue(&db, Selector::All) else {
            panic!("a space-wide requeue selects");
        };
        assert_eq!((again.queued, again.skipped), (2, 1));
        assert!(
            again.newly_queued.is_empty(),
            "a queued memory stays queued once"
        );

        let DerivationRequeueOutcome::Selected(since) =
            requeue(&db, Selector::CreatedSince { unix_nanos: 15 })
        else {
            panic!("a since requeue selects");
        };
        assert_eq!((since.queued, since.skipped), (1, 1));

        let DerivationRequeueOutcome::Selected(one) = requeue(&db, Selector::Memory(forgotten))
        else {
            panic!("the space holds the forgotten memory");
        };
        assert_eq!((one.queued, one.skipped), (0, 1));
    }

    #[test]
    fn requeue_of_a_memory_outside_the_space_is_not_found() {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("generation.redb")).unwrap();
        seed(&db, 1, 10, true);
        assert_eq!(
            requeue(&db, Selector::Memory(MemoryId::pack(7, 9, 1))),
            DerivationRequeueOutcome::MemoryNotFound
        );
    }
}
