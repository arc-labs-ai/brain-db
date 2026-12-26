//! `MEMORY_IVF_LIST` is the single owner of IVF list membership. The manifest
//! directory owns chunks, and the chunks are derived contents.
//!
//! Every row has `placed_seq <= applied <= published manifest sequence`.
//! Callers must fsync the chunks, publish manifest sequence N, and then commit
//! the placements together with `applied = N` in one records transaction.
//! At load, reconcile a store whose applied sequence trails the published
//! sequence before C5-medium can use it. C5-medium requires the applied
//! sequence in its records snapshot to equal the pinned view's sequence.

use std::ops::Bound::{Excluded, Unbounded};

use brain_core::MemoryId;
use redb::{ReadTransaction, ReadableTable, TableDefinition, WriteTransaction};

use super::memory_ivf_pending::{put_pointer, PendingPlacementWriter};
use super::vector_pointer::{VectorPointer, MEMORY_VECTOR_POINTERS_TABLE};

/// Big-endian memory ID to IVF list and manifest sequence of placement.
const MEMORY_IVF_LIST: TableDefinition<[u8; 16], (u32, u64)> =
    TableDefinition::new("__memory_ivf_list");
/// Latest publication whose geometry comes exclusively from its list members.
const MEMORY_IVF_MEMBER_GEOMETRY: TableDefinition<(), u64> =
    TableDefinition::new("__memory_ivf_member_geometry");
/// Singleton manifest sequence whose placements have been committed.
const MEMORY_IVF_APPLIED: TableDefinition<(), u64> = TableDefinition::new("__memory_ivf_applied");
/// IVF list to the number of codes removed from records since its last rewrite.
const MEMORY_IVF_DEAD: TableDefinition<u32, u64> = TableDefinition::new("__memory_ivf_dead");
/// Singleton space erasure epoch used to validate manifest publication.
const MEMORY_IVF_ERASURE_EPOCH: TableDefinition<(), u64> =
    TableDefinition::new("__memory_ivf_erasure_epoch");

/// Pending re-centring work, one row per list with its latest touching epoch.
const MEMORY_IVF_ERASURE_LISTS: TableDefinition<u32, u64> =
    TableDefinition::new("__memory_ivf_erasure_lists");

#[derive(Debug, thiserror::Error)]
pub enum MemoryIvfListError {
    #[error("redb storage error: {0}")]
    Storage(#[from] redb::StorageError),
    #[error("redb table error: {0}")]
    Table(#[from] redb::TableError),
    #[error("IVF placement sequence {offered} is older than applied sequence {applied}")]
    StaleSequence { applied: u64, offered: u64 },
    #[error("IVF row sequence {placed} exceeds publication sequence {published}")]
    UnpublishedPlacement { placed: u64, published: u64 },
    #[error("IVF erasure epoch overflow")]
    ErasureEpochOverflow,
}

#[derive(Debug, thiserror::Error)]
pub enum MembershipTableError {
    #[error("redb storage error: {0}")]
    Storage(#[from] redb::StorageError),
    #[error("redb table error: {0}")]
    Table(#[from] redb::TableError),
}

impl From<MembershipTableError> for MemoryIvfListError {
    fn from(error: MembershipTableError) -> Self {
        match error {
            MembershipTableError::Storage(source) => Self::Storage(source),
            MembershipTableError::Table(source) => Self::Table(source),
        }
    }
}

/// Open every IVF membership table so snapshots can read an empty store.
pub fn materialize(wtxn: &WriteTransaction) -> Result<(), redb::TableError> {
    wtxn.open_table(MEMORY_IVF_LIST)?;
    wtxn.open_table(MEMORY_IVF_APPLIED)?;
    wtxn.open_table(MEMORY_IVF_DEAD)?;
    wtxn.open_table(MEMORY_IVF_ERASURE_EPOCH)?;
    wtxn.open_table(MEMORY_IVF_ERASURE_LISTS)?;
    Ok(())
}

/// A memory's list and the manifest sequence that placed it there.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Placement {
    list: u32,
    placed_seq: u64,
}

impl Placement {
    pub fn list(&self) -> u32 {
        self.list
    }

    pub fn placed_seq(&self) -> u64 {
        self.placed_seq
    }
}

pub fn placement(
    rtxn: &ReadTransaction,
    memory: MemoryId,
) -> Result<Option<Placement>, MemoryIvfListError> {
    let table = rtxn.open_table(MEMORY_IVF_LIST)?;
    let placement = table.get(memory.to_be_bytes())?.map(|row| {
        let (list, placed_seq) = row.value();
        Placement { list, placed_seq }
    });
    Ok(placement)
}

/// The manifest sequence applied in this snapshot, or zero before any commit.
pub fn applied(rtxn: &ReadTransaction) -> Result<u64, MemoryIvfListError> {
    let table = rtxn.open_table(MEMORY_IVF_APPLIED)?;
    let sequence = table.get(())?.map_or(0, |row| row.value());
    Ok(sequence)
}

/// The number of codes removed from records since the list was last rewritten.
pub fn dead(rtxn: &ReadTransaction, list: u32) -> Result<u64, MemoryIvfListError> {
    let table = rtxn.open_table(MEMORY_IVF_DEAD)?;
    let count = table.get(list)?.map_or(0, |row| row.value());
    Ok(count)
}

/// The space's erasure epoch in this snapshot, or zero before its first erasure.
pub fn erasure_epoch(rtxn: &ReadTransaction) -> Result<u64, MemoryIvfListError> {
    let table = rtxn.open_table(MEMORY_IVF_ERASURE_EPOCH)?;
    let epoch = table.get(())?.map_or(0, |row| row.value());
    Ok(epoch)
}

/// Read the current erasure epoch under the records writer.
pub fn erasure_epoch_for_write(wtxn: &WriteTransaction) -> Result<u64, MemoryIvfListError> {
    let table = wtxn.open_table(MEMORY_IVF_ERASURE_EPOCH)?;
    let epoch = table.get(())?.map_or(0, |row| row.value());
    Ok(epoch)
}

/// Checkpoint the lists these memories touched before the hard-forget
/// cascade removes their membership. Repeated touches update one row.
pub fn checkpoint_erasure_lists(
    wtxn: &WriteTransaction,
    memories: &[MemoryId],
) -> Result<(), MemoryIvfListError> {
    if memories.is_empty() {
        return Ok(());
    }
    let epoch = erasure_epoch_for_write(wtxn)?;
    let placements = wtxn.open_table(MEMORY_IVF_LIST)?;
    let mut pending = wtxn.open_table(MEMORY_IVF_ERASURE_LISTS)?;
    for memory in memories {
        if let Some(row) = placements.get(memory.to_be_bytes())? {
            let (list, _) = row.value();
            pending.insert(list, epoch)?;
        }
    }
    Ok(())
}

/// Read a page of pending list IDs and their latest touching epochs in list
/// order. Finishing the subject sweep leaves these rows for re-centring.
pub fn pending_erasure_lists(
    rtxn: &ReadTransaction,
    after: Option<u32>,
    limit: usize,
) -> Result<Vec<(u32, u64)>, MemoryIvfListError> {
    let table = rtxn.open_table(MEMORY_IVF_ERASURE_LISTS)?;
    let rows = table.range((after.map_or(Unbounded, Excluded), Unbounded))?;
    rows.take(limit)
        .map(|row| {
            let (list, epoch) = row?;
            Ok((list.value(), epoch.value()))
        })
        .collect()
}

/// Visit the durable list checkpoint without allocating a page of placements.
pub fn visit_pending_erasure_lists(
    rtxn: &ReadTransaction,
    mut visit: impl FnMut(u32, u64),
) -> Result<(), MemoryIvfListError> {
    let table = rtxn.open_table(MEMORY_IVF_ERASURE_LISTS)?;
    for row in table.iter()? {
        let (list, epoch) = row?;
        visit(list.value(), epoch.value());
    }
    Ok(())
}

/// Whether this publication's centroids were derived from their own lists.
pub fn has_ivf_member_geometry(
    rtxn: &ReadTransaction,
    sequence: u64,
) -> Result<bool, MemoryIvfListError> {
    let table = match rtxn.open_table(MEMORY_IVF_MEMBER_GEOMETRY) {
        Ok(table) => table,
        Err(redb::TableError::TableDoesNotExist(_)) => return Ok(false),
        Err(error) => return Err(error.into()),
    };
    let certified = table.get(())?.is_some_and(|row| row.value() == sequence);
    Ok(certified)
}

/// Clear the list work covered by a durably retired replacement. A later
/// erasure can have touched the same list before that retirement completed.
pub fn clear_erasure_lists_through(
    wtxn: &WriteTransaction,
    epoch: u64,
) -> Result<(), MemoryIvfListError> {
    let mut table = wtxn.open_table(MEMORY_IVF_ERASURE_LISTS)?;
    for row in table.extract_if(.., |_, touched| touched <= epoch)? {
        row?;
    }
    Ok(())
}

/// Placements and list rewrites belonging to one published manifest sequence.
pub struct PlacementCommit {
    sequence: u64,
    placed: Vec<(MemoryId, u32)>,
    rewritten: Vec<u32>,
    geometry: PublishedGeometry,
}

enum PublishedGeometry {
    Uncertified,
    Members,
    Recentred { source: u64 },
}

impl PlacementCommit {
    pub fn new(sequence: u64) -> Self {
        Self {
            sequence,
            placed: Vec::new(),
            rewritten: Vec::new(),
            geometry: PublishedGeometry::Uncertified,
        }
    }

    /// A base whose geometric summaries were accumulated over its placements.
    pub fn for_member_geometry(sequence: u64) -> Self {
        Self {
            geometry: PublishedGeometry::Members,
            ..Self::new(sequence)
        }
    }

    /// A standalone base that rewrites geometry and preserves list IDs.
    pub fn recentered(sequence: u64, source: u64) -> Self {
        Self {
            geometry: PublishedGeometry::Recentred { source },
            ..Self::new(sequence)
        }
    }

    pub fn recentered_from(&self) -> Option<u64> {
        match self.geometry {
            PublishedGeometry::Recentred { source } => Some(source),
            PublishedGeometry::Members | PublishedGeometry::Uncertified => None,
        }
    }

    pub fn sequence(&self) -> u64 {
        self.sequence
    }

    pub fn place(&mut self, memory: MemoryId, list: u32) {
        self.placed.push((memory, list));
    }

    pub fn rewrote(&mut self, list: u32) {
        self.rewritten.push(list);
    }
}

/// Counts the placement entries written and skipped in a batch.
#[derive(Debug, PartialEq, Eq)]
pub struct CommittedPlacements {
    placed: usize,
    skipped_without_vector: usize,
}

impl CommittedPlacements {
    pub fn placed(&self) -> usize {
        self.placed
    }

    pub fn skipped_without_vector(&self) -> usize {
        self.skipped_without_vector
    }
}

/// Apply a published manifest's placements, rewrites, and sequence together.
///
/// The latest applied sequence may be re-applied. A memory must still have a
/// vector pointer in this transaction for its placement to be written.
///
/// # Errors
/// A stale sequence is refused before any writes. The caller must abort the
/// transaction on error.
pub fn commit_placements(
    wtxn: &WriteTransaction,
    commit: &PlacementCommit,
) -> Result<CommittedPlacements, MemoryIvfListError> {
    commit_manifest_placements(wtxn, commit, false)
}

/// Apply membership and advance its frontier in the caller's transaction.
pub fn write_placements<E: From<MemoryIvfListError>>(
    wtxn: &WriteTransaction,
    sequence: u64,
    replacing_base: Option<u64>,
    write: impl FnOnce(&mut PlacementWriter<'_>) -> Result<(), E>,
) -> Result<CommittedPlacements, E> {
    let mut applied_table = wtxn
        .open_table(MEMORY_IVF_APPLIED)
        .map_err(MemoryIvfListError::from)?;
    let applied = applied_table
        .get(())
        .map_err(MemoryIvfListError::from)?
        .map_or(0, |row| row.value());
    if sequence < applied {
        return Err(MemoryIvfListError::StaleSequence {
            applied,
            offered: sequence,
        }
        .into());
    }

    let mut writer = PlacementWriter {
        sequence,
        pointers: wtxn
            .open_table(MEMORY_VECTOR_POINTERS_TABLE)
            .map_err(MemoryIvfListError::from)?,
        placements: wtxn
            .open_table(MEMORY_IVF_LIST)
            .map_err(MemoryIvfListError::from)?,
        pending: PendingPlacementWriter::open(wtxn, (sequence > applied).then_some(applied))
            .map_err(MemoryIvfListError::from)?,
        result: CommittedPlacements {
            placed: 0,
            skipped_without_vector: 0,
        },
    };
    write(&mut writer)?;
    let PlacementWriter {
        pointers,
        mut placements,
        pending,
        result,
        ..
    } = writer;
    drop(pending);
    if let Some(base) = replacing_base.filter(|_| applied != 0) {
        // A new base supersedes every older list. A surviving vector that the
        // base omitted returns to the pending index.
        (|| -> Result<(), MemoryIvfListError> {
            for removed in placements.extract_if(.., |_, (_, placed_seq)| placed_seq < base)? {
                let (key, _) = removed?;
                let id = key.value();
                if let Some(pointer) = pointers.get(id)? {
                    put_pointer(
                        wtxn,
                        MemoryId::from_be_bytes(id),
                        None,
                        decode_pointer(pointer.value())?,
                    )?;
                }
            }
            wtxn.delete_table(MEMORY_IVF_DEAD)?;
            wtxn.open_table(MEMORY_IVF_DEAD)?;
            Ok(())
        })()?;
    }
    applied_table
        .insert((), sequence)
        .map_err(MemoryIvfListError::from)?;
    Ok(result)
}

pub struct PlacementWriter<'txn> {
    sequence: u64,
    pointers: redb::Table<'txn, [u8; 16], [u8; super::vector_pointer::VECTOR_POINTER_BYTES]>,
    placements: redb::Table<'txn, [u8; 16], (u32, u64)>,
    pending: PendingPlacementWriter<'txn>,
    result: CommittedPlacements,
}

impl PlacementWriter<'_> {
    pub fn place(
        &mut self,
        memory: MemoryId,
        list: u32,
        sequence: u64,
    ) -> Result<(), MemoryIvfListError> {
        if sequence > self.sequence {
            return Err(MemoryIvfListError::UnpublishedPlacement {
                placed: sequence,
                published: self.sequence,
            });
        }
        let key = memory.to_be_bytes();
        if let Some(row) = self.pointers.get(key)? {
            self.pending.place(memory, decode_pointer(row.value())?)?;
            self.placements.insert(key, (list, sequence))?;
            self.result.placed += 1;
        } else {
            self.result.skipped_without_vector += 1;
        }
        Ok(())
    }
}

fn decode_pointer(
    bytes: [u8; super::vector_pointer::VECTOR_POINTER_BYTES],
) -> Result<VectorPointer, redb::StorageError> {
    VectorPointer::from_bytes(bytes).map_err(|_| {
        redb::StorageError::Corrupted("IVF placement has an invalid stored vector pointer".into())
    })
}

/// Apply a manifest's placements, replacing old membership when publishing a base.
pub fn commit_manifest_placements(
    wtxn: &WriteTransaction,
    commit: &PlacementCommit,
    replaces_base: bool,
) -> Result<CommittedPlacements, MemoryIvfListError> {
    let result = write_placements(
        wtxn,
        commit.sequence,
        (replaces_base && commit.recentered_from().is_none()).then_some(commit.sequence),
        |writer| {
            for &(memory, list) in &commit.placed {
                writer.place(memory, list, commit.sequence)?;
            }
            Ok::<_, MemoryIvfListError>(())
        },
    )?;
    if !commit.rewritten.is_empty() {
        let mut dead = wtxn.open_table(MEMORY_IVF_DEAD)?;
        for &list in &commit.rewritten {
            dead.remove(list)?;
        }
    }
    if !matches!(commit.geometry, PublishedGeometry::Uncertified) {
        wtxn.open_table(MEMORY_IVF_MEMBER_GEOMETRY)?
            .insert((), commit.sequence)?;
    }
    Ok(result)
}

/// Remove a memory's membership and count its code as dead in that list.
///
/// Returns the removed membership's list for the erasure checkpoint. An
/// absent memory leaves all counts unchanged.
///
/// # Errors
/// The caller must abort the transaction on error.
pub fn remove_memory(
    wtxn: &WriteTransaction,
    memory: MemoryId,
) -> Result<Option<u32>, MembershipTableError> {
    let mut placements = wtxn.open_table(MEMORY_IVF_LIST)?;
    let Some(row) = placements.remove(memory.to_be_bytes())? else {
        return Ok(None);
    };
    let (list, _) = row.value();
    let mut dead = wtxn.open_table(MEMORY_IVF_DEAD)?;
    let count = dead.get(list)?.map_or(0, |row| row.value());
    // Compaction triggers when dead >= live. At u64::MAX the count reads as
    // "all dead". Saturation takes 2^64 removals and preserves that decision.
    dead.insert(list, count.saturating_add(1))?;
    Ok(Some(list))
}

/// Fence live builds in the first transaction of a subject erasure.
/// A manifest whose recorded epoch differs is refused at publish.
pub fn advance_erasure_epoch(wtxn: &WriteTransaction) -> Result<u64, MemoryIvfListError> {
    let mut table = wtxn.open_table(MEMORY_IVF_ERASURE_EPOCH)?;
    let epoch = table.get(())?.map_or(0, |row| row.value());
    let next = epoch
        .checked_add(1)
        .ok_or(MemoryIvfListError::ErasureEpochOverflow)?;
    table.insert((), next)?;
    Ok(next)
}

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use crate::tables::vector_pointer::{
        memory_vector_pointer_put, memory_vector_pointer_remove, SealedUnder, VectorPointer,
    };
    use crate::test_support::write_memory;
    use crate::{MetadataDb, RowScope, SpaceMemoryState};
    use brain_core::{NamespaceId, RequestId, SpaceId};
    use brain_storage::wal::payload::{ForgetMode, ForgetPayload, ForgetReason};
    use proptest::prelude::*;
    use redb::{ReadableDatabase, ReadableTableMetadata};

    fn scope() -> RowScope {
        RowScope::new(NamespaceId::from(7), SpaceId::from([1; 16]))
    }

    fn memory(slot: u64) -> MemoryId {
        MemoryId::pack(scope().namespace().raw(), slot, 1)
    }

    fn give_vector(wtxn: &WriteTransaction, id: MemoryId) {
        write_memory(wtxn, scope(), id).unwrap();
        let pointer = VectorPointer::new(2, 4096, 0, SealedUnder::Space).unwrap();
        memory_vector_pointer_put(wtxn, id, pointer).unwrap();
    }

    #[test]
    fn materialize_all_tables_creates_empty_ivf_tables() {
        let dir = tempfile::tempdir().unwrap();
        let db = super::super::fresh_db(&dir);
        let rtxn = db.begin_read().unwrap();
        assert_eq!(placement(&rtxn, memory(1)).unwrap(), None);
        assert_eq!(applied(&rtxn).unwrap(), 0);
        assert_eq!(dead(&rtxn, 3).unwrap(), 0);
        assert_eq!(erasure_epoch(&rtxn).unwrap(), 0);
    }

    #[test]
    fn a_hard_forget_removes_the_row_and_counts_its_list_dead() {
        let dir = tempfile::tempdir().unwrap();
        let db = super::super::fresh_db(&dir);
        let removed = memory(1);
        let retained = memory(2);
        let wtxn = db.begin_write().unwrap();
        let mut commit = PlacementCommit::new(1);
        for id in [removed, retained] {
            give_vector(&wtxn, id);
            commit.place(id, 3);
        }
        commit_placements(&wtxn, &commit).unwrap();
        wtxn.commit().unwrap();

        for _ in 0..2 {
            let wtxn = db.begin_write().unwrap();
            memory_vector_pointer_remove(&wtxn, removed).unwrap();
            wtxn.commit().unwrap();

            let rtxn = db.begin_read().unwrap();
            assert_eq!(placement(&rtxn, removed).unwrap(), None);
            let retained = placement(&rtxn, retained).unwrap().unwrap();
            assert_eq!(retained.list(), 3);
            assert_eq!(retained.placed_seq(), 1);
            assert_eq!(dead(&rtxn, 3).unwrap(), 1);
        }
    }

    #[test]
    fn a_soft_forget_keeps_the_row() {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("memory.redb")).unwrap();
        let id = memory(1);
        let wtxn = db.write_txn().unwrap();
        give_vector(&wtxn, id);
        let mut commit = PlacementCommit::new(1);
        commit.place(id, 3);
        commit_placements(&wtxn, &commit).unwrap();
        wtxn.commit().unwrap();
        let before = placement(&db.read_txn().unwrap(), id).unwrap();
        assert!(before.is_some());

        let forget = |lsn, timestamp, mode, request| {
            let wtxn = db.write_txn().unwrap();
            let payload = ForgetPayload {
                memory_id: id,
                request_id: RequestId::from([request; 16]),
                space_id: scope().space(),
                namespace_id: scope().namespace(),
                mode,
                reason: ForgetReason::ClientRequest,
            };
            let prior = db
                .forget_memory_in_txn(&wtxn, lsn, timestamp, &payload)
                .unwrap();
            wtxn.commit().unwrap();
            prior
        };

        let forgot_at = 1_700_000_000_000_000_001;
        assert_eq!(
            forget(2, forgot_at, ForgetMode::Soft, 1),
            SpaceMemoryState::Active
        );
        {
            let rtxn = db.read_txn().unwrap();
            assert_eq!(placement(&rtxn, id).unwrap(), before);
            assert_eq!(dead(&rtxn, 3).unwrap(), 0);
        }
        assert_eq!(
            forget(3, forgot_at + 1, ForgetMode::Hard, 2),
            SpaceMemoryState::SoftForgotten
        );
        let rtxn = db.read_txn().unwrap();
        assert_eq!(placement(&rtxn, id).unwrap(), None);
        assert_eq!(dead(&rtxn, 3).unwrap(), 1);
    }

    #[derive(Debug)]
    enum Step {
        Apply(u64, Vec<(usize, usize)>, usize),
        Remove(usize),
        Replay,
    }

    proptest! {
        #[test]
        fn a_placement_never_names_a_sequence_past_the_applied_one(
            steps in prop::collection::vec(
                prop_oneof![
                    (0..=8u64, prop::collection::vec((0..3usize, 0..2usize), 1..=3), 0..2usize)
                        .prop_map(|(seq, entries, rewritten)| Step::Apply(seq, entries, rewritten)),
                    (0..3usize).prop_map(Step::Remove),
                    Just(()).prop_map(|()| Step::Replay),
                ],
                1..=16,
            )
        ) {
            let dir = tempfile::tempdir().unwrap();
            let db = super::super::fresh_db(&dir);
            let ids = [memory(1), memory(2), memory(3)];
            let wtxn = db.begin_write().unwrap();
            for id in ids {
                give_vector(&wtxn, id);
            }
            wtxn.commit().unwrap();

            let mut has_vector = [true; 3];
            let mut expected = [None; 3];
            let mut dead_counts = [0; 2];
            let mut last_applied = 0;
            let mut latest = None;
            for step in steps {
                let wtxn = db.begin_write().unwrap();
                match step {
                    Step::Remove(index) => {
                        memory_vector_pointer_remove(&wtxn, ids[index]).unwrap();
                        has_vector[index] = false;
                        if let Some((list, _)) = expected[index].take() {
                            dead_counts[list] += 1;
                        }
                    }
                    Step::Apply(..) | Step::Replay => {
                        let (sequence, entries, rewritten) = match &step {
                            Step::Apply(sequence, entries, rewritten) => (*sequence, entries, *rewritten),
                            Step::Replay => {
                                let Some((sequence, entries, rewritten)) = &latest else {
                                    continue;
                                };
                                (*sequence, entries, *rewritten)
                            }
                            Step::Remove(_) => unreachable!(),
                        };
                        let mut commit = PlacementCommit::new(sequence);
                        for &(index, list) in entries {
                            commit.place(ids[index], list as u32);
                        }
                        commit.rewrote(rewritten as u32);
                        let result = commit_placements(&wtxn, &commit);
                        if sequence < last_applied {
                            prop_assert!(matches!(
                                result,
                                Err(MemoryIvfListError::StaleSequence { applied, offered })
                                    if applied == last_applied && offered == sequence
                            ), "stale sequence {sequence} was not refused at {last_applied}");
                        } else {
                            let result = result.unwrap();
                            let mut written = 0;
                            for &(index, list) in entries {
                                if has_vector[index] {
                                    expected[index] = Some((list, sequence));
                                    written += 1;
                                }
                            }
                            prop_assert_eq!(result.placed(), written);
                            prop_assert_eq!(result.skipped_without_vector(), entries.len() - written);
                            dead_counts[rewritten] = 0;
                            last_applied = sequence;
                            if let Step::Apply(sequence, entries, rewritten) = step {
                                latest = Some((sequence, entries, rewritten));
                            }
                        }
                    }
                }
                // Commit even a stale refusal to check that it made no writes.
                wtxn.commit().unwrap();

                let rtxn = db.begin_read().unwrap();
                let current = applied(&rtxn).unwrap();
                prop_assert_eq!(current, last_applied);
                let rows = rtxn.open_table(MEMORY_IVF_LIST).unwrap().len().unwrap();
                prop_assert_eq!(rows as usize, expected.iter().flatten().count());
                for (id, expected) in ids.into_iter().zip(expected) {
                    let found = placement(&rtxn, id).unwrap();
                    if let Some(found) = found {
                        prop_assert!(found.placed_seq() <= current);
                    }
                    prop_assert_eq!(found.map(|p| (p.list() as usize, p.placed_seq())), expected);
                }
                for (list, count) in dead_counts.into_iter().enumerate() {
                    prop_assert_eq!(dead(&rtxn, list as u32).unwrap(), count);
                }
            }
        }
    }

    #[test]
    fn a_placement_of_a_memory_without_a_vector_is_skipped() {
        let dir = tempfile::tempdir().unwrap();
        let db = super::super::fresh_db(&dir);
        let missing = memory(1);
        let removed = memory(2);
        let wtxn = db.begin_write().unwrap();
        write_memory(&wtxn, scope(), missing).unwrap();
        give_vector(&wtxn, removed);
        let mut commit = PlacementCommit::new(1);
        commit.place(missing, 3);
        commit.place(removed, 3);
        let first = commit_placements(&wtxn, &commit).unwrap();
        assert_eq!(first.placed(), 1);
        assert_eq!(first.skipped_without_vector(), 1);
        wtxn.commit().unwrap();
        assert_eq!(placement(&db.begin_read().unwrap(), missing).unwrap(), None);

        let wtxn = db.begin_write().unwrap();
        memory_vector_pointer_remove(&wtxn, removed).unwrap();
        let replay = commit_placements(&wtxn, &commit).unwrap();
        assert_eq!(replay.placed(), 0);
        assert_eq!(replay.skipped_without_vector(), 2);
        wtxn.commit().unwrap();

        let rtxn = db.begin_read().unwrap();
        assert_eq!(placement(&rtxn, missing).unwrap(), None);
        assert_eq!(placement(&rtxn, removed).unwrap(), None);
        assert_eq!(applied(&rtxn).unwrap(), commit.sequence());
        assert_eq!(dead(&rtxn, 3).unwrap(), 1);
    }

    #[test]
    fn rewriting_a_list_clears_its_dead_count() {
        let dir = tempfile::tempdir().unwrap();
        let db = super::super::fresh_db(&dir);
        let wtxn = db.begin_write().unwrap();
        let mut commit = PlacementCommit::new(1);
        let members = [(memory(1), 3), (memory(2), 4)];
        for (id, list) in members {
            give_vector(&wtxn, id);
            commit.place(id, list);
        }
        commit_placements(&wtxn, &commit).unwrap();
        for (id, list) in members {
            assert_eq!(remove_memory(&wtxn, id).unwrap(), Some(list));
            assert_eq!(remove_memory(&wtxn, id).unwrap(), None);
        }
        wtxn.commit().unwrap();
        {
            let rtxn = db.begin_read().unwrap();
            assert_eq!(dead(&rtxn, 3).unwrap(), 1);
            assert_eq!(dead(&rtxn, 4).unwrap(), 1);
        }

        let wtxn = db.begin_write().unwrap();
        let mut rewritten = PlacementCommit::new(2);
        rewritten.rewrote(3);
        commit_placements(&wtxn, &rewritten).unwrap();
        wtxn.commit().unwrap();
        let rtxn = db.begin_read().unwrap();
        assert_eq!(dead(&rtxn, 3).unwrap(), 0);
        assert_eq!(dead(&rtxn, 4).unwrap(), 1);
        assert_eq!(applied(&rtxn).unwrap(), 2);
    }

    #[test]
    fn the_erasure_epoch_only_advances() {
        let dir = tempfile::tempdir().unwrap();
        let db = super::super::fresh_db(&dir);
        let original = db.begin_read().unwrap();
        assert_eq!(erasure_epoch(&original).unwrap(), 0);
        for epoch in 1..=2 {
            let wtxn = db.begin_write().unwrap();
            assert_eq!(advance_erasure_epoch(&wtxn).unwrap(), epoch);
            wtxn.commit().unwrap();
            assert_eq!(erasure_epoch(&db.begin_read().unwrap()).unwrap(), epoch);
        }
        assert_eq!(erasure_epoch(&original).unwrap(), 0);

        let wtxn = db.begin_write().unwrap();
        wtxn.open_table(MEMORY_IVF_ERASURE_EPOCH)
            .unwrap()
            .insert((), u64::MAX - 1)
            .unwrap();
        assert_eq!(advance_erasure_epoch(&wtxn).unwrap(), u64::MAX);
        assert!(matches!(
            advance_erasure_epoch(&wtxn),
            Err(MemoryIvfListError::ErasureEpochOverflow)
        ));
        wtxn.commit().unwrap();
        assert_eq!(erasure_epoch(&db.begin_read().unwrap()).unwrap(), u64::MAX);
    }
}
