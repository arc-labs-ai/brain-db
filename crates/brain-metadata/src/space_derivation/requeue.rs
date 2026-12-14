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
use std::ops::Bound::{Excluded, Included};

use brain_core::MemoryId;
use brain_storage::wal::payload::{
    DerivationRequeueSelector, SchemaPage, SchemaPageError, SchemaPageNext, SchemaPageSource,
    MAX_SCHEMA_PAGE_ROWS,
};
use brain_storage::SpaceIdentity;
use redb::{ReadTransaction, ReadableTable, WriteTransaction};

use super::{DerivationOrigin, RECEIPTS};
use crate::extraction::queue::{extraction_queue_enqueue, ExtractionQueueError};
use crate::space_schema::{SchemaRebuildError, SchemaRebuildState, SchemaScan};
use crate::tables::extraction_queue::EXTRACTION_QUEUE_TABLE;
use crate::tables::memory::{MemoryMetadata, MEMORIES_BY_SCOPE_TABLE, MEMORIES_TABLE};
use crate::tables::scope::RowScope;
use crate::tables::SPACE_ASSERTION_SETS_TABLE;

/// What a requeue selected.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DerivationRequeue {
    /// Selected memories on the queue once the requeue commits.
    pub queued: u64,
    /// Selected memories not queued: forgotten, or already derived.
    pub skipped: u64,
    /// The queued memories that were not on the queue before.
    pub newly_queued: Vec<MemoryId>,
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
    select(
        &memories,
        members.as_ref(),
        queue.as_ref(),
        receipts.as_ref(),
        scope,
        selector,
    )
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
        select(
            &memories,
            Some(&members),
            Some(&queue),
            Some(&receipts),
            scope,
            selector,
        )?
    };
    if let DerivationRequeueOutcome::Selected(selected) = &outcome {
        for memory_id in &selected.newly_queued {
            extraction_queue_enqueue(txn, *memory_id, now_unix_nanos)?;
        }
    }
    Ok(outcome)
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
    queue: Option<&impl ReadableTable<[u8; 16], u64>>,
    receipts: Option<&impl ReadableTable<[u8; 17], &'static [u8]>>,
    scope: RowScope,
    selector: DerivationRequeueSelector,
) -> Result<DerivationRequeueOutcome, DerivationRequeueError> {
    let mut selected = DerivationRequeue::default();
    let mut consider = |row: &MemoryMetadata| -> Result<(), DerivationRequeueError> {
        let memory_id = MemoryId::from_be_bytes(row.memory_id_bytes);
        let derived = match receipts {
            Some(receipts) => receipts
                .get(DerivationOrigin::Extraction { memory_id }.key())?
                .is_some(),
            None => false,
        };
        if !is_live(row) || derived {
            selected.skipped += 1;
            return Ok(());
        }
        let on_queue = match queue {
            Some(queue) => queue.get(row.memory_id_bytes)?.is_some(),
            None => false,
        };
        if !on_queue {
            selected.newly_queued.push(memory_id);
        }
        selected.queued += 1;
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
