//! Pointer-ordered pending IVF rows for one generation. The existing records
//! store's `CheckpointDurability` covers these tables and the pointer and
//! placement writes committed with them.
//!
//! Unplaced rows have no IVF membership. Recent rows first acquired membership
//! at the current applied sequence and remain pending to an older pinned view.

use std::marker::PhantomData;
use std::ops::Bound::{Excluded, Unbounded};

use brain_core::MemoryId;
use redb::{
    ReadOnlyTable, ReadTransaction, ReadableTable, ReadableTableMetadata, StorageError, Table,
    TableDefinition, WriteTransaction,
};

use super::memory_ivf_list::{applied, MembershipTableError, MemoryIvfListError};
use super::vector_pointer::VectorPointer;

type Position = (u64, u64, u16);
type RowKey = (u64, u64, u16, [u8; 16]);
type PendingTable = TableDefinition<'static, RowKey, ()>;
type ReadRows = ReadOnlyTable<RowKey, ()>;
type WriteRows<'txn> = Table<'txn, RowKey, ()>;

const UNPLACED: PendingTable = TableDefinition::new("__memory_ivf_unplaced");
const RECENT: PendingTable = TableDefinition::new("__memory_ivf_recent");
const RECENT_FLOOR: TableDefinition<(), u64> = TableDefinition::new("__memory_ivf_recent_floor");

/// Leaf payload per entry: 18 B for the position and 16 B for the memory ID
/// in the key, plus 0 B for the unit value. redb 5.0.1 `src/tuple_types.rs`
/// concatenates fixed-width fields and `src/types.rs` gives unit width zero.
/// `src/tree_store/btree_base.rs` (`LeafAccessor::key_section_start`) uses
/// zero offset bytes per fixed-width entry and a shared four-byte leaf header.
pub const PENDING_ENTRY_BYTES: usize = 18 + 16;

#[derive(Debug, thiserror::Error)]
pub enum PendingIndexError {
    #[error("redb storage error: {0}")]
    Storage(#[from] redb::StorageError),
    #[error("redb table error: {0}")]
    Table(#[from] redb::TableError),
    #[error("IVF view {view} predates the retained placements floor {floor}")]
    ViewPredatesRetainedPlacements { view: u64, floor: u64 },
}

pub fn materialize(wtxn: &WriteTransaction) -> Result<(), redb::TableError> {
    wtxn.open_table(UNPLACED)?;
    wtxn.open_table(RECENT)?;
    wtxn.open_table(RECENT_FLOOR)?;
    Ok(())
}

/// A position in vector append order.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct PendingPosition(Position);

impl PendingPosition {
    fn key(self, memory: [u8; 16]) -> RowKey {
        let (segment, frame_offset, row_index) = self.0;
        (segment, frame_offset, row_index, memory)
    }
}

impl From<(u64, u64, u16)> for PendingPosition {
    fn from(components: (u64, u64, u16)) -> Self {
        Self(components)
    }
}

impl From<VectorPointer> for PendingPosition {
    fn from(pointer: VectorPointer) -> Self {
        Self((pointer.segment, pointer.frame_offset, pointer.row_index()))
    }
}

fn insert(table: &mut WriteRows<'_>, key: RowKey) -> Result<(), StorageError> {
    if table.insert(key, ())?.is_some() {
        return Err(StorageError::Corrupted(
            "pending pointer key is already indexed in this table".into(),
        ));
    }
    Ok(())
}

enum IndexedAs {
    Unplaced,
    Recent,
}

fn remove_indexed(
    unplaced: &mut WriteRows<'_>,
    recent: &mut WriteRows<'_>,
    key: RowKey,
) -> Result<Option<IndexedAs>, StorageError> {
    match (
        unplaced.remove(key)?.is_some(),
        recent.remove(key)?.is_some(),
    ) {
        (true, true) => Err(StorageError::Corrupted(
            "pending pointer key is both unplaced and recently placed".into(),
        )),
        (true, false) => Ok(Some(IndexedAs::Unplaced)),
        (false, true) => Ok(Some(IndexedAs::Recent)),
        (false, false) => Ok(None),
    }
}

/// Index a new pointer or move an indexed pointer to its new position.
/// The caller must abort the records transaction on error.
pub fn put_pointer(
    wtxn: &WriteTransaction,
    memory: MemoryId,
    old: Option<VectorPointer>,
    new: VectorPointer,
) -> Result<(), MembershipTableError> {
    let memory = memory.to_be_bytes();
    let key = PendingPosition::from(new).key(memory);
    let mut unplaced = wtxn.open_table(UNPLACED)?;
    let mut recent = wtxn.open_table(RECENT)?;
    let target = match old {
        Some(old) => remove_indexed(
            &mut unplaced,
            &mut recent,
            PendingPosition::from(old).key(memory),
        )?,
        None => Some(IndexedAs::Unplaced),
    };
    if let Some(target) = target {
        let (table, other) = match target {
            IndexedAs::Unplaced => (&mut unplaced, &recent),
            IndexedAs::Recent => (&mut recent, &unplaced),
        };
        if other.get(key)?.is_some() {
            return Err(StorageError::Corrupted(
                "pending pointer key is already indexed in the other table".into(),
            )
            .into());
        }
        insert(table, key)?;
    }
    Ok(())
}

/// Delete a pointer from the pending index in the transaction that removes it.
/// The caller must abort the records transaction on error.
pub fn remove_pointer(
    wtxn: &WriteTransaction,
    memory: MemoryId,
    old: VectorPointer,
) -> Result<(), MembershipTableError> {
    remove_indexed(
        &mut wtxn.open_table(UNPLACED)?,
        &mut wtxn.open_table(RECENT)?,
        PendingPosition::from(old).key(memory.to_be_bytes()),
    )?;
    Ok(())
}

/// Pending-index writes made by one IVF placement commit.
pub struct PendingPlacementWriter<'txn> {
    unplaced: WriteRows<'txn>,
    recent: WriteRows<'txn>,
}

impl<'txn> PendingPlacementWriter<'txn> {
    /// An advancing commit supplies its previous applied sequence; a replay
    /// retains the existing floor and recent rows. The caller must abort the
    /// records transaction on error.
    pub fn open(
        wtxn: &'txn WriteTransaction,
        previous_applied: Option<u64>,
    ) -> Result<Self, MembershipTableError> {
        if let Some(floor) = previous_applied {
            wtxn.delete_table(RECENT)?;
            wtxn.open_table(RECENT_FLOOR)?.insert((), floor)?;
        }
        Ok(Self {
            unplaced: wtxn.open_table(UNPLACED)?,
            recent: wtxn.open_table(RECENT)?,
        })
    }

    /// Retain first placements for pinned views that predate this commit.
    /// The caller must abort the records transaction on error.
    pub fn place(&mut self, memory: MemoryId, pointer: VectorPointer) -> Result<(), StorageError> {
        let key = PendingPosition::from(pointer).key(memory.to_be_bytes());
        if self.unplaced.remove(key)?.is_some() {
            insert(&mut self.recent, key)?;
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PendingEntry {
    memory: MemoryId,
    position: PendingPosition,
}

impl PendingEntry {
    pub fn memory(&self) -> MemoryId {
        self.memory
    }

    pub fn position(&self) -> PendingPosition {
        self.position
    }
}

#[derive(Debug, Eq, PartialEq)]
pub struct PendingPage {
    rows: Vec<PendingEntry>,
    rows_left: u64,
}

impl PendingPage {
    pub fn rows(&self) -> &[PendingEntry] {
        &self.rows
    }

    pub fn rows_left(&self) -> u64 {
        self.rows_left
    }
}

pub struct PendingReader<'txn> {
    unplaced: ReadRows,
    recent: ReadRows,
    applied: u64,
    floor: u64,
    snapshot: PhantomData<&'txn ReadTransaction>,
}

impl<'txn> PendingReader<'txn> {
    pub fn open(rtxn: &'txn ReadTransaction) -> Result<Self, PendingIndexError> {
        Ok(Self {
            unplaced: rtxn.open_table(UNPLACED)?,
            recent: rtxn.open_table(RECENT)?,
            applied: applied(rtxn).map_err(|error| match error {
                MemoryIvfListError::Storage(source) => PendingIndexError::Storage(source),
                MemoryIvfListError::Table(source) => PendingIndexError::Table(source),
                error => {
                    StorageError::Corrupted(format!("could not read applied IVF sequence: {error}"))
                        .into()
                }
            })?,
            floor: rtxn
                .open_table(RECENT_FLOOR)?
                .get(())?
                .map_or(0, |row| row.value()),
            snapshot: PhantomData,
        })
    }

    fn tables_for_view(
        &self,
        view: u64,
    ) -> Result<(&ReadRows, Option<&ReadRows>), PendingIndexError> {
        let recent = if view < self.applied {
            if view < self.floor {
                return Err(PendingIndexError::ViewPredatesRetainedPlacements {
                    view,
                    floor: self.floor,
                });
            }
            Some(&self.recent)
        } else {
            None
        };
        Ok((&self.unplaced, recent))
    }

    /// The exact pending count for this view in O(1).
    pub fn count(&self, view_sequence: u64) -> Result<u64, PendingIndexError> {
        let (unplaced, recent) = self.tables_for_view(view_sequence)?;
        total_rows(unplaced, recent)
    }

    /// Read a prefix strictly after `after` and count the remaining suffix.
    /// The position cursor skips every key at `after`. A frame row holds one
    /// memory, so shared positions occur only in fixtures.
    /// Beyond the range seeks, work is O(rows returned + pending rows at or
    /// before `after`), independent of placed rows and the omitted suffix.
    pub fn pending(
        &self,
        view_sequence: u64,
        after: Option<PendingPosition>,
        limit: usize,
    ) -> Result<PendingPage, PendingIndexError> {
        let (unplaced, recent) = self.tables_for_view(view_sequence)?;
        let after = after.map(|position| position.key([u8::MAX; 16]));
        let total = total_rows(unplaced, recent)?;
        let mut rows_left = total;
        if let Some(after) = after {
            for table in std::iter::once(unplaced).chain(recent) {
                for row in table.range(..=after)? {
                    row?;
                    #[cfg(test)]
                    pending_observation::visit();
                    rows_left = subtract_rows(rows_left, 1)?;
                }
            }
        }
        let limit = limit.min(usize::try_from(rows_left).unwrap_or(usize::MAX));
        let mut rows = Vec::with_capacity(limit);
        if limit != 0 {
            let bounds = (after.map_or(Unbounded, Excluded), Unbounded);
            let mut unplaced = entries(unplaced, bounds)?;
            let mut recent = recent
                .map(|table| entries(table, bounds))
                .transpose()?
                .into_iter()
                .flatten();
            let mut unplaced_head = unplaced.next().transpose()?;
            let mut recent_head = recent.next().transpose()?;
            loop {
                let take_unplaced = match (&unplaced_head, &recent_head) {
                    (Some(left), Some(right)) => match left.cmp(right) {
                        std::cmp::Ordering::Less => true,
                        std::cmp::Ordering::Greater => false,
                        std::cmp::Ordering::Equal => {
                            return Err(StorageError::Corrupted(
                                "pending pointer key is both unplaced and recently placed".into(),
                            )
                            .into());
                        }
                    },
                    (Some(_), None) => true,
                    (None, Some(_)) => false,
                    (None, None) => break,
                };
                let head = if take_unplaced {
                    &mut unplaced_head
                } else {
                    &mut recent_head
                };
                let (segment, frame_offset, row_index, memory) =
                    head.take().expect("merge selects a present row");
                rows.push(PendingEntry {
                    memory: MemoryId::from_be_bytes(memory),
                    position: PendingPosition((segment, frame_offset, row_index)),
                });
                if rows.len() == limit {
                    break;
                }
                *head = if take_unplaced {
                    unplaced.next().transpose()?
                } else {
                    recent.next().transpose()?
                };
            }
        }
        Ok(PendingPage {
            rows_left: subtract_rows(rows_left, rows.len() as u64)?,
            rows,
        })
    }
}

fn total_rows(unplaced: &ReadRows, recent: Option<&ReadRows>) -> Result<u64, PendingIndexError> {
    // redb 5.0.1 src/tree_store/btree.rs Btree::len reads the entry count
    // from the committed root header (self.root.map_or(0, |x| x.length)).
    let recent = recent.map_or(Ok(0), ReadableTableMetadata::len)?;
    unplaced
        .len()?
        .checked_add(recent)
        .ok_or_else(|| StorageError::Corrupted("pending row count overflow".into()).into())
}

fn subtract_rows(total: u64, rows: u64) -> Result<u64, PendingIndexError> {
    total.checked_sub(rows).ok_or_else(|| {
        StorageError::Corrupted("pending rows exceed the root entry counts".into()).into()
    })
}

fn entries(
    table: &ReadRows,
    bounds: (std::ops::Bound<RowKey>, std::ops::Bound<RowKey>),
) -> Result<impl Iterator<Item = Result<RowKey, StorageError>> + '_, StorageError> {
    Ok(table.range(bounds)?.map(|row| {
        let (key, _) = row?;
        #[cfg(test)]
        pending_observation::visit();
        Ok(key.value())
    }))
}

#[cfg(test)]
mod pending_observation {
    use std::cell::Cell;

    thread_local! {
        static VISITS: Cell<Option<usize>> = const { Cell::new(None) };
    }

    #[cfg(not(miri))]
    struct Observation;

    #[cfg(not(miri))]
    impl Drop for Observation {
        fn drop(&mut self) {
            VISITS.set(None);
        }
    }

    #[cfg(not(miri))]
    pub fn observe<T>(run: impl FnOnce() -> T) -> (T, usize) {
        assert!(VISITS.get().is_none());
        VISITS.set(Some(0));
        let _observation = Observation;
        let result = run();
        (result, VISITS.get().unwrap())
    }

    pub fn visit() {
        if let Some(visits) = VISITS.get() {
            VISITS.set(Some(visits + 1));
        }
    }
}

#[cfg(all(test, not(miri)))]
mod tests {
    use brain_core::{NamespaceId, RequestId, SpaceId};
    use brain_storage::wal::payload::{ForgetMode, ForgetPayload, ForgetReason};
    use proptest::prelude::*;
    use redb::Value;

    use crate::tables::memory_ivf_list::{commit_placements, PlacementCommit};
    use crate::tables::vector_pointer::{
        memory_vector_pointer_put, memory_vector_pointer_remove, SealedUnder,
    };
    use crate::test_support::write_memory;
    use crate::{MetadataDb, RowScope};

    use super::*;

    const NAMESPACE: NamespaceId = NamespaceId(7);
    // Timestamp immediately after the fixture's memory ingest time.
    const FORGOT_AT: u64 = 1_700_000_000_000_000_001;

    fn scope() -> RowScope {
        RowScope::new(NAMESPACE, SpaceId::from([1; 16]))
    }

    fn memory(slot: u64) -> MemoryId {
        MemoryId::pack(NAMESPACE.raw(), slot, 1)
    }

    fn entry(slot: u64, key: Position) -> PendingEntry {
        PendingEntry {
            memory: memory(slot),
            position: key.into(),
        }
    }

    fn pointer((segment, offset, row): Position) -> VectorPointer {
        VectorPointer::new(segment, offset, row, SealedUnder::Space).unwrap()
    }

    fn seed(wtxn: &WriteTransaction, rows: &[PendingEntry]) {
        for row in rows {
            write_memory(wtxn, scope(), row.memory()).unwrap();
            memory_vector_pointer_put(wtxn, row.memory(), pointer(row.position().0)).unwrap();
        }
    }

    fn place(wtxn: &WriteTransaction, sequence: u64, slots: impl IntoIterator<Item = u64>) {
        let mut commit = PlacementCommit::new(sequence);
        for slot in slots {
            commit.place(memory(slot), 0);
        }
        commit_placements(wtxn, &commit).unwrap();
    }

    #[test]
    fn pending_rows_after_a_position_are_the_unplaced_rows_in_pointer_order_up_to_the_limit() {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("records.redb")).unwrap();
        let pending = [
            entry(4, (1, 40, 1)),
            entry(2, (1, 40, 2)),
            entry(1, (1, 80, 0)),
            entry(5, (2, 40, 0)),
        ];
        let placed = entry(3, (1, 10, 0));
        let wtxn = db.write_txn().unwrap();
        seed(
            &wtxn,
            &[pending[2], placed, pending[0], pending[3], pending[1]],
        );
        place(&wtxn, 1, [3]);
        wtxn.commit().unwrap();

        let rtxn = db.read_txn().unwrap();
        let reader = PendingReader::open(&rtxn).unwrap();
        for after in [
            None,
            Some(placed.position()),
            Some(pending[1].position()),
            Some((1, 90, 0).into()),
            Some(pending[3].position()),
        ] {
            let start = pending.partition_point(|row| Some(row.position()) <= after);
            for limit in 0..=pending.len() + 1 {
                let end = (start + limit).min(pending.len());
                let page = reader.pending(1, after, limit).unwrap();
                assert_eq!(page.rows(), &pending[start..end]);
                assert_eq!(page.rows_left(), (pending.len() - end) as u64);
            }
        }
    }

    #[test]
    fn shared_positions_order_by_memory_and_each_write_updates_only_its_own_key() {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("records.redb")).unwrap();
        let shared = (1, 1, 0);
        let first = entry(1, shared);
        let recent = entry(2, shared);
        let last = entry(3, shared);
        let later = entry(4, (1, 1, 1));
        let wtxn = db.write_txn().unwrap();
        seed(&wtxn, &[last, later, recent, first]);
        place(&wtxn, 1, [2]);
        wtxn.commit().unwrap();

        let rtxn = db.read_txn().unwrap();
        let reader = PendingReader::open(&rtxn).unwrap();
        assert_eq!(
            reader.pending(0, None, 4).unwrap().rows(),
            &[first, recent, last, later]
        );
        assert_eq!(
            reader.pending(1, None, 4).unwrap().rows(),
            &[first, last, later]
        );
        let page = reader.pending(0, Some(shared.into()), 1).unwrap();
        assert_eq!(page.rows(), &[later]);
        assert_eq!(page.rows_left(), 0);

        let moved = entry(1, (2, 0, 0));
        let wtxn = db.write_txn().unwrap();
        memory_vector_pointer_put(&wtxn, first.memory(), pointer(moved.position().0)).unwrap();
        memory_vector_pointer_remove(&wtxn, recent.memory()).unwrap();
        wtxn.commit().unwrap();

        let rtxn = db.read_txn().unwrap();
        let reader = PendingReader::open(&rtxn).unwrap();
        assert_eq!(reader.count(0).unwrap(), 3);
        assert_eq!(
            reader.pending(0, None, 4).unwrap().rows(),
            &[last, later, moved]
        );
    }

    #[derive(Debug)]
    enum Step {
        Write(u64, u64, u16),
        Place(u64, Vec<(u64, u32)>),
        Remove(u64),
        Forget(u64, ForgetMode),
    }

    #[derive(Default, Clone, Copy)]
    struct ModelRow {
        position: Option<PendingPosition>,
        first_placement: Option<u64>,
        hard_forgotten: bool,
    }

    proptest! {
        #[test]
        fn the_pending_count_stays_exact_across_write_place_erase_and_hard_forget(
            steps in prop::collection::vec(
                prop_oneof![
                    (0..6u64, 1..=3u64, 0..3u16).prop_map(|(slot, segment, row)| Step::Write(slot, segment, row)),
                    (0..=2u64, prop::collection::vec((0..6u64, 0..3u32), 1..=6))
                        .prop_map(|(advance, entries)| Step::Place(advance, entries)),
                    (0..6u64).prop_map(Step::Remove),
                    (0..6u64, prop_oneof![Just(ForgetMode::Hard), Just(ForgetMode::Soft)])
                        .prop_map(|(slot, mode)| Step::Forget(slot, mode)),
                ],
                1..=32,
            ),
        ) {
            let dir = tempfile::tempdir().unwrap();
            let db = MetadataDb::open(dir.path().join("records.redb")).unwrap();
            let mut model = [ModelRow::default(); 6];
            let mut applied = 0;
            let mut floor = 0;
            for (step_no, step) in steps.into_iter().enumerate() {
                let wtxn = db.write_txn().unwrap();
                match step {
                    Step::Write(slot, segment, row) => {
                        let model = &mut model[slot as usize];
                        if !model.hard_forgotten {
                            // Slots own separate frame offsets, so positions never alias.
                            let key = (segment, slot, row);
                            seed(&wtxn, &[entry(slot, key)]);
                            model.position = Some(key.into());
                        }
                    }
                    Step::Place(advance, entries) => {
                        if advance != 0 {
                            floor = applied;
                            applied += advance;
                        }
                        let mut commit = PlacementCommit::new(applied);
                        for (slot, list) in entries {
                            commit.place(memory(slot), list);
                            let row = &mut model[slot as usize];
                            if row.position.is_some() {
                                row.first_placement.get_or_insert(applied);
                            }
                        }
                        commit_placements(&wtxn, &commit).unwrap();
                    }
                    Step::Remove(slot) => {
                        memory_vector_pointer_remove(&wtxn, memory(slot)).unwrap();
                        model[slot as usize].position = None;
                        model[slot as usize].first_placement = None;
                    }
                    Step::Forget(slot, mode) => {
                        let lsn = step_no as u64 + 2;
                        let payload = ForgetPayload {
                            memory_id: memory(slot),
                            request_id: RequestId::from(u128::from(lsn).to_be_bytes()),
                            space_id: scope().space(),
                            namespace_id: NAMESPACE,
                            mode,
                            reason: ForgetReason::ClientRequest,
                        };
                        db.forget_memory_in_txn(&wtxn, lsn, FORGOT_AT + lsn, &payload).unwrap();
                        if matches!(mode, ForgetMode::Hard) {
                            model[slot as usize] = ModelRow { hard_forgotten: true, ..ModelRow::default() };
                        }
                    }
                }
                wtxn.commit().unwrap();

                let rtxn = db.read_txn().unwrap();
                let reader = PendingReader::open(&rtxn).unwrap();
                for view in 0..floor {
                    for error in [reader.count(view).unwrap_err(), reader.pending(view, None, 0).unwrap_err()] {
                        assert!(matches!(error, PendingIndexError::ViewPredatesRetainedPlacements { view: rejected, floor: retained } if rejected == view && retained == floor));
                    }
                }
                for view in floor..=applied + 1 {
                    let mut expected: Vec<_> = model.iter().enumerate().filter_map(|(slot, row)| {
                        let position = row.position?;
                        row.first_placement.is_none_or(|sequence| sequence > view)
                            .then_some(PendingEntry { memory: memory(slot as u64), position })
                    }).collect();
                    expected.sort_unstable_by_key(PendingEntry::position);
                    prop_assert_eq!(reader.count(view).unwrap(), expected.len() as u64);
                    let mut after = None;
                    let mut seen = 0;
                    loop {
                        let page = reader.pending(view, after, 2).unwrap();
                        let end = (seen + 2).min(expected.len());
                        prop_assert_eq!(page.rows(), &expected[seen..end]);
                        prop_assert_eq!(page.rows_left(), (expected.len() - end) as u64);
                        if page.rows_left() == 0 {
                            break;
                        }
                        after = page.rows().last().map(PendingEntry::position);
                        seen = end;
                    }
                }
            }
        }
    }

    #[test]
    fn a_subject_erasure_removes_its_rows_from_the_pending_index() {
        use std::sync::Arc;

        use brain_core::SubjectId;
        use brain_crypto::{generate_kek, GenerationKeystore, KeyRing, LogSigner, MemoryReplica};
        use brain_storage::wal::Lsn;
        use brain_storage::{NamespaceUuid, SpaceIdentity};

        use crate::space_subject_erasure::{
            space_subject_sweep, GenerationSubjectErased, SubjectSweepLimit,
        };
        use crate::tables::memory::MEMORIES_TABLE;
        use crate::GenerationRootKeys;

        let dir = tempfile::tempdir().unwrap();
        let db = crate::test_support::open_fixture_store(
            dir.path().join("records.redb"),
            NAMESPACE.raw(),
        );
        let identity = SpaceIdentity::new(
            NamespaceUuid::allocate(),
            scope().space(),
            uuid::Uuid::now_v7(),
        )
        .unwrap();
        let subject = SubjectId::from_bytes([2; 16]);
        let signer = LogSigner::generate().unwrap();
        let ring = KeyRing::new(1, generate_kek().unwrap().as_ref()).unwrap();
        let mut custody = GenerationKeystore::create(
            &dir.path().join("custody"),
            Arc::new(MemoryReplica::new()),
            signer.verifier(),
        )
        .unwrap();
        let mut root = GenerationRootKeys::new(identity, &mut custody, &ring).unwrap();
        let binding = root.mint_root().unwrap().binding();
        root.admit_payload_key(binding, Some(subject)).unwrap();

        let wtxn = db.write_txn().unwrap();
        let erased = memory(1);
        write_memory(&wtxn, scope(), erased).unwrap();
        {
            let mut memories = wtxn.open_table(MEMORIES_TABLE).unwrap();
            let mut row = memories.get(erased.to_be_bytes()).unwrap().unwrap().value();
            row.subject_bytes = Some(subject.to_bytes());
            memories.insert(erased.to_be_bytes(), row).unwrap();
        }
        memory_vector_pointer_put(
            &wtxn,
            erased,
            VectorPointer::new(1, 0, 0, SealedUnder::Subject).unwrap(),
        )
        .unwrap();
        let retained = entry(2, (2, 0, 0));
        seed(&wtxn, &[retained]);
        wtxn.commit().unwrap();
        let before = db.read_txn().unwrap();
        assert_eq!(PendingReader::open(&before).unwrap().count(0).unwrap(), 2);

        let destroyed = root
            .destroy_subject_payload(&signer, binding, subject, FORGOT_AT / 1_000_000 + 1)
            .unwrap();
        let erased = GenerationSubjectErased::new(identity, subject, destroyed.data_key()).unwrap();
        let wtxn = db.statement_write_txn().unwrap();
        let sweep = space_subject_sweep(
            &db,
            &wtxn,
            &root,
            binding,
            &erased,
            NAMESPACE,
            SubjectSweepLimit::new(1).unwrap(),
            (Lsn(2), 0),
        )
        .unwrap();
        assert_eq!(sweep.step().memories(), &[memory(1)]);
        wtxn.commit().unwrap();

        let rtxn = db.read_txn().unwrap();
        let reader = PendingReader::open(&rtxn).unwrap();
        assert_eq!(reader.count(0).unwrap(), 1);
        assert_eq!(reader.pending(0, None, 2).unwrap().rows(), &[retained]);
    }

    #[test]
    fn pending_reads_touch_keys_in_proportion_to_the_rows_returned_not_the_space() {
        use super::pending_observation::observe;

        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("records.redb")).unwrap();
        let wtxn = db.write_txn().unwrap();
        for slot in 1..=2048 {
            seed(&wtxn, &[entry(slot, (1, slot, 0))]);
        }
        place(&wtxn, 1, 1..=2048);
        let backlog = [
            entry(2049, (2, 0, 0)),
            entry(2050, (2, 0, 1)),
            entry(2051, (2, 0, 2)),
            entry(2052, (3, 0, 0)),
            entry(2053, (3, 1, 0)),
            entry(2054, (3, 2, 0)),
        ];
        seed(&wtxn, &backlog);
        place(&wtxn, 2, [2049, 2051, 2053]);
        wtxn.commit().unwrap();

        let rtxn = db.read_txn().unwrap();
        let reader = PendingReader::open(&rtxn).unwrap();
        let (count, visits) = observe(|| reader.count(1).unwrap());
        assert_eq!((count, visits), (6, 0));
        let (page, visits) = observe(|| reader.pending(1, None, 2).unwrap());
        assert_eq!(page.rows(), &backlog[..2]);
        assert_eq!(page.rows_left(), 4);
        assert!(visits <= page.rows().len() + 1);

        let (page, visits) = observe(|| reader.pending(1, Some(backlog[1].position()), 1).unwrap());
        assert_eq!(page.rows(), &backlog[2..3]);
        assert_eq!(page.rows_left(), 3);
        assert!(visits <= page.rows().len() + 2 + 1);
        let (page, visits) = observe(|| reader.pending(1, None, 0).unwrap());
        assert_eq!((page.rows().len(), page.rows_left(), visits), (0, 6, 0));
    }

    #[test]
    fn a_reopened_store_sees_the_same_pending_set() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("records.redb");
        let db = MetadataDb::open(&path).unwrap();
        let wtxn = db.write_txn().unwrap();
        seed(
            &wtxn,
            &[
                entry(1, (1, 1, 0)),
                entry(2, (1, 1, 1)),
                entry(3, (1, 1, 2)),
            ],
        );
        place(&wtxn, 1, [1]);
        place(&wtxn, 2, [2]);
        wtxn.commit().unwrap();
        let read = |db: &MetadataDb| {
            let rtxn = db.read_txn().unwrap();
            let reader = PendingReader::open(&rtxn).unwrap();
            (
                reader.count(1).unwrap(),
                reader.pending(1, None, 1).unwrap(),
            )
        };
        let before = read(&db);
        assert_eq!(before.0, 2);
        assert_eq!(before.1.rows(), &[entry(2, (1, 1, 1))]);
        assert_eq!(before.1.rows_left(), 1);
        drop(db);
        let db = MetadataDb::open(&path).unwrap();
        assert_eq!(read(&db), before);
    }

    #[test]
    fn a_view_before_the_latest_placement_still_sees_the_rows_that_placement_took() {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("records.redb")).unwrap();
        let rows = [
            entry(1, (1, 1, 0)),
            entry(2, (1, 2, 0)),
            entry(3, (1, 3, 0)),
        ];
        let wtxn = db.write_txn().unwrap();
        seed(&wtxn, &rows);
        place(&wtxn, 1, [1]);
        place(&wtxn, 3, [1, 2]);
        let mut replay = PlacementCommit::new(3);
        replay.place(memory(1), 1);
        replay.place(memory(2), 1);
        commit_placements(&wtxn, &replay).unwrap();
        wtxn.commit().unwrap();

        let rtxn = db.read_txn().unwrap();
        let reader = PendingReader::open(&rtxn).unwrap();
        for view in [1, 2] {
            assert_eq!(reader.count(view).unwrap(), 2);
            assert_eq!(reader.pending(view, None, 3).unwrap().rows(), &rows[1..]);
        }
        for view in [3, 4] {
            assert_eq!(reader.count(view).unwrap(), 1);
            assert_eq!(reader.pending(view, None, 3).unwrap().rows(), &rows[2..]);
        }
    }

    #[test]
    fn a_view_older_than_the_retained_placements_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("records.redb")).unwrap();
        let wtxn = db.write_txn().unwrap();
        place(&wtxn, 2, []);
        place(&wtxn, 5, []);
        wtxn.commit().unwrap();

        let rtxn = db.read_txn().unwrap();
        let reader = PendingReader::open(&rtxn).unwrap();
        assert!(matches!(
            reader.count(1),
            Err(PendingIndexError::ViewPredatesRetainedPlacements { view: 1, floor: 2 })
        ));
        assert!(matches!(
            reader.pending(1, None, 0),
            Err(PendingIndexError::ViewPredatesRetainedPlacements { view: 1, floor: 2 })
        ));
        assert_eq!(reader.count(2).unwrap(), 0);
    }

    #[test]
    fn relocating_a_pointer_keeps_its_pending_state() {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("records.redb")).unwrap();
        let wtxn = db.write_txn().unwrap();
        seed(
            &wtxn,
            &[
                entry(1, (1, 1, 0)),
                entry(2, (1, 1, 1)),
                entry(3, (1, 1, 2)),
            ],
        );
        place(&wtxn, 1, [1]);
        place(&wtxn, 2, [2]);
        let recent = entry(2, (2, 1, 0));
        let unplaced = entry(3, (2, 1, 1));
        for row in [entry(1, (2, 0, 0)), recent, unplaced] {
            memory_vector_pointer_put(&wtxn, row.memory(), pointer(row.position().0)).unwrap();
        }
        wtxn.commit().unwrap();

        let rtxn = db.read_txn().unwrap();
        let reader = PendingReader::open(&rtxn).unwrap();
        assert_eq!(
            reader.pending(1, None, 4).unwrap().rows(),
            &[recent, unplaced]
        );
        assert_eq!(reader.pending(2, None, 4).unwrap().rows(), &[unplaced]);
    }

    #[test]
    fn a_pending_entry_costs_the_documented_bytes() {
        let key = <RowKey as Value>::fixed_width().unwrap();
        let value = <() as Value>::fixed_width().unwrap();
        assert_eq!(key, 18 + 16);
        assert_eq!(value, 0);
        assert_eq!(key + value, PENDING_ENTRY_BYTES);
    }
}
