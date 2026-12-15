//! Exact lifecycle membership and totals within a namespace and space.

use std::num::NonZeroUsize;
use std::ops::{Bound, ControlFlow};

use brain_core::{MemoryId, MemoryKind};
use redb::{ReadTransaction, ReadableTable, TableDefinition, TableError, WriteTransaction};

use super::header::SpaceStatsError;
use crate::memory_kind_byte::memory_kind_to_u8;
use crate::tables::{
    memory::{MemoryMetadata, MemoryTimelineEnd, MEMORIES_TABLE},
    scope::RowScope,
};

type CountKey = [u8; 21];
type TimelineKey = [u8; 45];

const LIFECYCLE_TIMELINE: TableDefinition<TimelineKey, ()> =
    TableDefinition::new("memory_lifecycle_timeline");
const LIFECYCLE_COUNTS: TableDefinition<CountKey, u64> =
    TableDefinition::new("memory_lifecycle_counts");

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum MemoryLifecycleState {
    Superseded = 1,
    Forgotten = 2,
}

impl MemoryLifecycleState {
    fn count_key(self, scope: RowScope) -> CountKey {
        scope_key(scope, self as u8)
    }

    /// Read the number of superseded memories of one kind in this snapshot.
    pub fn read_superseded_kind_count(
        txn: &ReadTransaction,
        scope: RowScope,
        kind: MemoryKind,
    ) -> Result<u64, LifecycleTimelineError> {
        read_count(
            txn,
            scope_key(scope, SUPERSEDED_KIND_START + memory_kind_to_u8(kind)),
        )
    }
}

const SUPERSEDED_KIND_START: u8 = 3;

fn scope_key(scope: RowScope, discriminator: u8) -> CountKey {
    let mut key = [0; 21];
    key[..4].copy_from_slice(&scope.namespace_id.to_be_bytes());
    key[4..20].copy_from_slice(&scope.space_id_bytes);
    key[20] = discriminator;
    key
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LifecycleEntry {
    state: MemoryLifecycleState,
    superseded_kind: Option<u8>,
    created_at: u64,
    id: [u8; 16],
}

impl LifecycleEntry {
    pub fn of(row: &MemoryMetadata, soft_tombstone: bool) -> Option<Self> {
        let state = if soft_tombstone {
            MemoryLifecycleState::Forgotten
        } else if row.is_active() && row.superseded_by().is_some() {
            MemoryLifecycleState::Superseded
        } else {
            return None;
        };
        Some(Self {
            state,
            superseded_kind: (state == MemoryLifecycleState::Superseded).then_some(row.kind),
            created_at: row.created_at_unix_nanos,
            id: row.memory_id_bytes,
        })
    }

    fn kind_count_key(self, scope: RowScope) -> Result<Option<CountKey>, SpaceStatsError> {
        self.superseded_kind
            .map(|kind| {
                SUPERSEDED_KIND_START
                    .checked_add(kind)
                    .map(|discriminator| scope_key(scope, discriminator))
                    .ok_or(SpaceStatsError::CorruptCardinality)
            })
            .transpose()
    }

    fn timeline_key(self, count_key: CountKey) -> TimelineKey {
        LifecycleTimelinePosition::from_prefix(count_key, self.created_at, self.id).0
    }
}

/// A creation-time and memory-ID position bound to one scope and lifecycle state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LifecycleTimelinePosition(TimelineKey);

impl LifecycleTimelinePosition {
    pub fn new(
        scope: RowScope,
        state: MemoryLifecycleState,
        created_at: u64,
        memory_id: MemoryId,
    ) -> Self {
        Self::from_prefix(state.count_key(scope), created_at, memory_id.to_be_bytes())
    }

    fn from_prefix(prefix: CountKey, created_at: u64, id: [u8; 16]) -> Self {
        let mut key = [0; 45];
        key[..21].copy_from_slice(&prefix);
        key[21..29].copy_from_slice(&created_at.to_be_bytes());
        key[29..].copy_from_slice(&id);
        Self(key)
    }

    pub fn created_at(self) -> u64 {
        let mut bytes = [0; 8];
        bytes.copy_from_slice(&self.0[21..29]);
        u64::from_be_bytes(bytes)
    }

    fn memory_id_bytes(self) -> [u8; 16] {
        let mut bytes = [0; 16];
        bytes.copy_from_slice(&self.0[29..]);
        bytes
    }

    pub fn memory_id(self) -> MemoryId {
        MemoryId::from_be_bytes(self.memory_id_bytes())
    }
}

#[derive(Debug, thiserror::Error)]
pub enum LifecycleTimelineError {
    #[error("redb table: {0}")]
    Table(#[from] TableError),
    #[error("redb storage: {0}")]
    Storage(#[from] redb::StorageError),
    #[error("lifecycle timeline cursor is outside the requested space or state")]
    CursorOutsideScope,
    #[error("lifecycle timeline references missing memory {:#034x}", .0.raw())]
    MissingMemory(MemoryId),
    #[error("lifecycle timeline references memory {:#034x} outside the requested space", .0.raw())]
    MemoryOutsideScope(MemoryId),
}

#[derive(Debug)]
pub struct LifecycleTimelineWalk {
    visited: usize,
    last_visited: Option<LifecycleTimelinePosition>,
    last_processed: Option<LifecycleTimelinePosition>,
    end: MemoryTimelineEnd,
}

impl LifecycleTimelineWalk {
    pub fn visited(&self) -> usize {
        self.visited
    }

    pub fn last_visited(&self) -> Option<LifecycleTimelinePosition> {
        self.last_visited
    }

    /// Exclusive resume position. A row that stopped the visitor remains eligible.
    pub fn last_processed(&self) -> Option<LifecycleTimelinePosition> {
        self.last_processed
    }

    pub fn end(&self) -> MemoryTimelineEnd {
        self.end
    }
}

/// Read the exact lifecycle total with one lookup in the supplied snapshot.
pub fn read_lifecycle_count(
    txn: &ReadTransaction,
    scope: RowScope,
    state: MemoryLifecycleState,
) -> Result<u64, LifecycleTimelineError> {
    read_count(txn, state.count_key(scope))
}

fn read_count(txn: &ReadTransaction, key: CountKey) -> Result<u64, LifecycleTimelineError> {
    let counts = txn.open_table(LIFECYCLE_COUNTS)?;
    let count = counts.get(key)?;
    Ok(count.map_or(0, |value| value.value()))
}

/// Walk one exact scope and lifecycle state by (created_at, memory_id).
/// A visitor break leaves its position unprocessed. The budget ends the walk without lookahead.
pub fn walk_lifecycle_timeline(
    txn: &ReadTransaction,
    scope: RowScope,
    state: MemoryLifecycleState,
    descending: bool,
    after: Option<LifecycleTimelinePosition>,
    budget: NonZeroUsize,
    mut visit: impl FnMut(
        LifecycleTimelinePosition,
        MemoryMetadata,
    ) -> Result<ControlFlow<()>, LifecycleTimelineError>,
) -> Result<LifecycleTimelineWalk, LifecycleTimelineError> {
    let prefix = state.count_key(scope);
    if after.is_some_and(|position| !position.0.starts_with(&prefix)) {
        return Err(LifecycleTimelineError::CursorOutsideScope);
    }

    let first = LifecycleTimelinePosition::from_prefix(prefix, 0, [0; 16]);
    let last = LifecycleTimelinePosition::from_prefix(prefix, u64::MAX, [u8::MAX; 16]);
    let lower = Bound::Included(first.0);
    let upper = Bound::Included(last.0);
    let bounds = match (descending, after) {
        (true, Some(position)) => (lower, Bound::Excluded(position.0)),
        (false, Some(position)) => (Bound::Excluded(position.0), upper),
        (_, None) => (lower, upper),
    };
    let timeline = txn.open_table(LIFECYCLE_TIMELINE)?;
    let memories = txn.open_table(MEMORIES_TABLE)?;
    let mut range = timeline.range(bounds)?;
    let mut progress = LifecycleTimelineWalk {
        visited: 0,
        last_visited: None,
        last_processed: None,
        end: MemoryTimelineEnd::Exhausted,
    };
    while progress.visited < budget.get() {
        let entry = if descending {
            range.next_back()
        } else {
            range.next()
        };
        let Some(entry) = entry else {
            return Ok(progress);
        };
        let (key, _) = entry?;
        let position = LifecycleTimelinePosition(key.value());
        progress.visited += 1;
        progress.last_visited = Some(position);
        let row = memories
            .get(position.memory_id_bytes())?
            .ok_or_else(|| LifecycleTimelineError::MissingMemory(position.memory_id()))?
            .value();
        if row.namespace_id != scope.namespace_id || row.space_id_bytes != scope.space_id_bytes {
            return Err(LifecycleTimelineError::MemoryOutsideScope(
                position.memory_id(),
            ));
        }
        if visit(position, row)?.is_break() {
            progress.end = MemoryTimelineEnd::VisitorStopped;
            return Ok(progress);
        }
        progress.last_processed = Some(position);
    }
    progress.end = MemoryTimelineEnd::VisitBudget;
    Ok(progress)
}

pub fn materialize(txn: &WriteTransaction) -> Result<(), TableError> {
    drop(txn.open_table(LIFECYCLE_TIMELINE)?);
    drop(txn.open_table(LIFECYCLE_COUNTS)?);
    Ok(())
}

/// Erase lifecycle rows for one exact scope, including entries without a source memory.
pub fn purge_lifecycle(txn: &WriteTransaction, scope: RowScope) -> Result<(), TableError> {
    let first = scope_key(scope, 0);
    let last = scope_key(scope, u8::MAX);
    let first_position = LifecycleTimelinePosition::from_prefix(first, 0, [0; 16]);
    let last_position = LifecycleTimelinePosition::from_prefix(last, u64::MAX, [u8::MAX; 16]);
    let mut timeline = txn.open_table(LIFECYCLE_TIMELINE)?;
    for entry in timeline.extract_if(first_position.0..=last_position.0, |_, _| true)? {
        entry?;
    }
    let mut counts = txn.open_table(LIFECYCLE_COUNTS)?;
    for entry in counts.extract_if(first..=last, |_, _| true)? {
        entry?;
    }
    Ok(())
}

/// Replace the timeline entry and update affected counts in the row's transaction.
pub fn record(
    txn: &WriteTransaction,
    scope: RowScope,
    before: Option<LifecycleEntry>,
    after: Option<LifecycleEntry>,
) -> Result<(), SpaceStatsError> {
    if before == after {
        return Ok(());
    }

    let mut counts = txn.open_table(LIFECYCLE_COUNTS)?;
    let mut timeline = txn.open_table(LIFECYCLE_TIMELINE)?;
    let old_count_key = before.map(|entry| entry.state.count_key(scope));
    let new_count_key = after.map(|entry| entry.state.count_key(scope));

    let count = |key: CountKey| -> Result<u64, SpaceStatsError> {
        Ok(counts.get(key)?.map_or(0, |value| value.value()))
    };
    let kind_key = |entry: Option<LifecycleEntry>| match entry {
        Some(entry) => entry.kind_count_key(scope),
        None => Ok(None),
    };
    let mut updates = [None; 4];
    for ((old, new), slots) in [
        (old_count_key, new_count_key),
        (kind_key(before)?, kind_key(after)?),
    ]
    .into_iter()
    .zip(updates.chunks_exact_mut(2))
    {
        if old != new {
            if let Some(key) = old {
                let value = count(key)?
                    .checked_sub(1)
                    .ok_or(SpaceStatsError::CorruptCardinality)?;
                slots[0] = Some((key, value));
            }
            if let Some(key) = new {
                let value = count(key)?
                    .checked_add(1)
                    .ok_or(SpaceStatsError::CorruptCardinality)?;
                slots[1] = Some((key, value));
            }
        }
    }

    let old_key = before
        .zip(old_count_key)
        .map(|(entry, key)| entry.timeline_key(key));
    let new_key = after
        .zip(new_count_key)
        .map(|(entry, key)| entry.timeline_key(key));
    if old_key != new_key {
        if let Some(key) = old_key {
            if timeline.get(key)?.is_none() {
                return Err(SpaceStatsError::CorruptCardinality);
            }
        }
        if let Some(key) = new_key {
            if timeline.get(key)?.is_some() {
                return Err(SpaceStatsError::CorruptCardinality);
            }
        }
        if let Some(key) = old_key {
            timeline.remove(key)?;
        }
        if let Some(key) = new_key {
            timeline.insert(key, ())?;
        }
    }
    for (key, value) in updates.into_iter().flatten() {
        if value == 0 {
            counts.remove(key)?;
        } else {
            counts.insert(key, value)?;
        }
    }
    Ok(())
}

#[cfg(test)]
pub mod purge_fixture {
    use redb::ReadableTableMetadata;

    use super::*;

    pub fn insert(
        txn: &WriteTransaction,
        scope: RowScope,
        state: MemoryLifecycleState,
        id: MemoryId,
        created_at: u64,
    ) -> Result<(), SpaceStatsError> {
        let entry = LifecycleEntry {
            state,
            superseded_kind: (state == MemoryLifecycleState::Superseded)
                .then_some(MemoryKind::Episodic as u8),
            created_at,
            id: id.to_be_bytes(),
        };
        record(txn, scope, None, Some(entry))
    }

    pub fn row_counts(txn: &ReadTransaction) -> Result<[(&'static str, u64); 2], TableError> {
        macro_rules! count {
            ($definition:expr) => {
                match txn.open_table($definition) {
                    Ok(table) => table.len()?,
                    Err(TableError::TableDoesNotExist(_)) => 0,
                    Err(error) => return Err(error),
                }
            };
        }
        Ok([
            ("memory_lifecycle_timeline", count!(LIFECYCLE_TIMELINE)),
            ("memory_lifecycle_counts", count!(LIFECYCLE_COUNTS)),
        ])
    }
}

#[cfg(test)]
mod tests {
    use redb::{Database, ReadableDatabase};

    use super::*;
    use crate::space_stats::fixtures::{row, NAMESPACE, SPACE};
    use crate::space_stats::header::StatsBank;
    use crate::space_stats::store::{write_control, SPACE_STATS_TABLE};
    use crate::space_stats::{
        record_transition, ControlState, SpaceStatsHeader, StatsBudget, StatsImage,
    };
    use crate::tables::memory::{flags, MEMORIES_TABLE};

    fn scope() -> RowScope {
        RowScope::from_bytes(NAMESPACE, SPACE)
    }

    fn write_row(
        txn: &WriteTransaction,
        before: Option<&MemoryMetadata>,
        after: Option<&MemoryMetadata>,
    ) -> Result<(), SpaceStatsError> {
        let mut rows = txn.open_table(MEMORIES_TABLE)?;
        if let Some(row) = after {
            rows.insert(row.memory_id_bytes, row)?;
        } else if let Some(row) = before {
            rows.remove(row.memory_id_bytes)?;
        }
        record_transition(
            txn,
            &StatsBudget::PER_SPACE,
            before.map(StatsImage::of),
            after.map(StatsImage::of),
        )?;
        Ok(())
    }

    fn assert_matches_records(db: &Database) {
        let txn = db.begin_read().unwrap();
        let memories = txn.open_table(MEMORIES_TABLE).unwrap();
        let mut expected_keys = Vec::new();
        let mut expected_counts = [0_u64; 2];
        let mut expected_superseded_by_kind = [0_u64; 3];
        for pair in memories.iter().unwrap() {
            let (_, row) = pair.unwrap();
            let row = row.value();
            let state = if !row.is_active()
                && !row.is_hard_forgotten()
                && row.tombstoned_at_unix_nanos.is_some()
            {
                2
            } else if row.is_active() && row.superseded_by().is_some() {
                1
            } else {
                continue;
            };
            expected_counts[state - 1] += 1;
            if state == 1 {
                expected_superseded_by_kind[usize::from(row.kind)] += 1;
            }
            let mut key = [0; 45];
            key[..4].copy_from_slice(&row.namespace_id.to_be_bytes());
            key[4..20].copy_from_slice(&row.space_id_bytes);
            key[20] = u8::try_from(state).unwrap();
            key[21..29].copy_from_slice(&row.created_at_unix_nanos.to_be_bytes());
            key[29..].copy_from_slice(&row.memory_id_bytes);
            expected_keys.push(key);
        }
        expected_keys.sort_unstable();
        let timeline = txn.open_table(LIFECYCLE_TIMELINE).unwrap();
        let actual_keys: Vec<_> = timeline
            .iter()
            .unwrap()
            .map(|entry| entry.unwrap().0.value())
            .collect();
        assert_eq!(actual_keys, expected_keys);
        let counts = txn.open_table(LIFECYCLE_COUNTS).unwrap();
        let actual_counts = [
            MemoryLifecycleState::Superseded,
            MemoryLifecycleState::Forgotten,
        ]
        .map(|state| {
            counts
                .get(state.count_key(scope()))
                .unwrap()
                .map_or(0, |v| v.value())
        });
        assert_eq!(actual_counts, expected_counts);
        let actual_superseded_by_kind = [
            MemoryKind::Episodic,
            MemoryKind::Semantic,
            MemoryKind::Consolidated,
        ]
        .map(|kind| MemoryLifecycleState::read_superseded_kind_count(&txn, scope(), kind).unwrap());
        assert_eq!(actual_superseded_by_kind, expected_superseded_by_kind);
    }

    fn soft_forget(row: &MemoryMetadata) -> MemoryMetadata {
        let mut forgotten = row.clone();
        forgotten.set_flag(flags::ACTIVE, false);
        forgotten.tombstoned_at_unix_nanos = Some(row.created_at_unix_nanos + 1);
        forgotten
    }

    #[test]
    fn memories_lifecycle_timeline_reader() {
        let db = Database::builder()
            .create_with_backend(redb::backends::InMemoryBackend::new())
            .unwrap();
        let states = [
            MemoryLifecycleState::Superseded,
            MemoryLifecycleState::Forgotten,
        ];
        let mut current: Vec<_> = (1..=5).map(|slot| row(slot, 1, 9, 100, true)).collect();
        let superseded: Vec<_> = current
            .iter_mut()
            .enumerate()
            .map(|(i, replacement)| {
                let mut original = row(i as u64 + 6, 1, 9, [101, 100, 100, 102, 100][i], true);
                assert!(original.link_replacement(replacement));
                original
            })
            .collect();
        let forgotten: Vec<_> = (0..5)
            .map(|i| row(i as u64 + 11, 1, 9, [101, 100, 100, 102, 100][i], false))
            .collect();
        let rows_by_state = [&superseded, &forgotten];
        let other_scope = RowScope::from_bytes(NAMESPACE, [5; 16]);
        let mut other = row(16, 1, 9, 100, false);
        other.space_id_bytes = other_scope.space_id_bytes;
        let other_entry = LifecycleEntry::of(&other, true).unwrap();
        let budget = NonZeroUsize::new(2).unwrap();

        for batch in [0..3, 3..5] {
            let txn = db.begin_write().unwrap();
            if batch.start == 0 {
                crate::tables::materialize_all_tables(&txn).unwrap();
                write_row(&txn, None, Some(&other)).unwrap();
            }
            for i in batch.clone() {
                for rows in [&current, &superseded, &forgotten] {
                    write_row(&txn, None, Some(&rows[i])).unwrap();
                }
            }
            txn.commit().unwrap();
            let read = db.begin_read().unwrap();
            for (state, rows) in states.into_iter().zip(rows_by_state) {
                let mut expected: Vec<_> = rows[..batch.end]
                    .iter()
                    .map(|row| (row.created_at_unix_nanos, row.memory_id_bytes))
                    .collect();
                expected.sort_unstable();
                for descending in [false, true] {
                    if descending {
                        expected.reverse();
                    }
                    let mut after = None;
                    let mut actual = Vec::new();
                    for page in expected.chunks(budget.get()) {
                        let progress = walk_lifecycle_timeline(
                            &read,
                            scope(),
                            state,
                            descending,
                            after,
                            budget,
                            |position, row| {
                                assert_eq!(row.space_id_bytes, SPACE);
                                assert_eq!(row.namespace_id, NAMESPACE);
                                assert_eq!(position.created_at(), row.created_at_unix_nanos);
                                assert_eq!(position.memory_id().to_be_bytes(), row.memory_id_bytes);
                                actual.push((row.created_at_unix_nanos, row.memory_id_bytes));
                                Ok(ControlFlow::Continue(()))
                            },
                        )
                        .unwrap();
                        let &(created_at, id) = page.last().unwrap();
                        after = Some(LifecycleTimelinePosition::new(
                            scope(),
                            state,
                            created_at,
                            MemoryId::from_be_bytes(id),
                        ));
                        assert_eq!(progress.visited(), page.len());
                        assert_eq!(progress.last_visited(), after);
                        assert_eq!(progress.last_processed(), after);
                        assert_eq!(
                            progress.end(),
                            if page.len() == budget.get() {
                                MemoryTimelineEnd::VisitBudget
                            } else {
                                MemoryTimelineEnd::Exhausted
                            }
                        );
                    }
                    assert_eq!(actual, expected);
                    assert_eq!(
                        read_lifecycle_count(&read, scope(), state).unwrap(),
                        actual.len() as u64
                    );
                }
            }
        }

        let [superseded, forgotten] = states;
        let read = db.begin_read().unwrap();
        let stopped =
            walk_lifecycle_timeline(&read, scope(), forgotten, false, None, budget, |_, _| {
                Ok(ControlFlow::Break(()))
            })
            .unwrap();
        assert_eq!(stopped.end(), MemoryTimelineEnd::VisitorStopped);
        assert_eq!(stopped.visited(), 1);
        assert!(stopped.last_visited().is_some());
        assert_eq!(stopped.last_processed(), None);

        let outside =
            LifecycleTimelinePosition(other_entry.timeline_key(forgotten.count_key(other_scope)));
        for (state, position) in [
            (forgotten, outside),
            (superseded, stopped.last_visited().unwrap()),
        ] {
            assert!(matches!(
                walk_lifecycle_timeline(
                    &read,
                    scope(),
                    state,
                    false,
                    Some(position),
                    budget,
                    |_, _| panic!("out-of-prefix cursor reached the visitor")
                ),
                Err(LifecycleTimelineError::CursorOutsideScope)
            ));
        }
        assert_eq!(
            read_lifecycle_count(&read, other_scope, forgotten).unwrap(),
            1
        );
        assert_eq!(
            read_lifecycle_count(&read, other_scope, superseded).unwrap(),
            0
        );
        drop(read);

        let txn = db.begin_write().unwrap();
        purge_lifecycle(&txn, scope()).unwrap();
        txn.commit().unwrap();
        let read = db.begin_read().unwrap();
        for kind in [
            MemoryKind::Episodic,
            MemoryKind::Semantic,
            MemoryKind::Consolidated,
        ] {
            assert_eq!(
                MemoryLifecycleState::read_superseded_kind_count(&read, scope(), kind).unwrap(),
                0
            );
        }
        drop(read);

        let txn = db.begin_write().unwrap();
        let corrupt = LifecycleEntry {
            created_at: 0,
            ..other_entry
        };
        record(&txn, scope(), None, Some(corrupt)).unwrap();
        txn.commit().unwrap();
        let read = db.begin_read().unwrap();
        let read_corrupt_row = |read: &ReadTransaction| {
            walk_lifecycle_timeline(read, scope(), forgotten, false, None, budget, |_, _| {
                panic!("corrupt entry reached the visitor")
            })
        };
        assert!(matches!(read_corrupt_row(&read),
            Err(LifecycleTimelineError::MemoryOutsideScope(id)) if id == outside.memory_id()));
        drop(read);

        let txn = db.begin_write().unwrap();
        txn.open_table(MEMORIES_TABLE)
            .unwrap()
            .remove(other.memory_id_bytes)
            .unwrap();
        txn.commit().unwrap();
        assert!(matches!(read_corrupt_row(&db.begin_read().unwrap()),
            Err(LifecycleTimelineError::MissingMemory(id)) if id == outside.memory_id()));
    }

    #[test]
    fn memories_lifecycle_timeline_index() {
        let db = Database::builder()
            .create_with_backend(redb::backends::InMemoryBackend::new())
            .unwrap();
        let txn = db.begin_write().unwrap();
        crate::tables::materialize_all_tables(&txn).unwrap();
        write_control(
            &mut txn.open_table(SPACE_STATS_TABLE).unwrap(),
            scope(),
            SpaceStatsHeader::ready(StatsBank::A),
        )
        .unwrap();
        let rows: Vec<_> = (1..=20)
            .map(|slot| row(slot, 1, 9, 1_000 + slot / 2, true))
            .collect();
        for row in &rows {
            write_row(&txn, None, Some(row)).unwrap();
        }
        txn.commit().unwrap();
        assert_matches_records(&db);

        let mut superseded = rows[0].clone();
        let mut replacement = rows[1].clone();
        assert!(superseded.link_replacement(&mut replacement));
        let txn = db.begin_write().unwrap();
        write_row(&txn, Some(&rows[0]), Some(&superseded)).unwrap();
        write_row(&txn, Some(&rows[1]), Some(&replacement)).unwrap();
        txn.commit().unwrap();
        assert_matches_records(&db);

        let forgotten = soft_forget(&superseded);
        let mut hard = forgotten.clone();
        hard.set_flag(flags::HARD_FORGOTTEN, true);
        let restored = soft_forget(&rows[2]);
        let reclaim = soft_forget(&rows[3]);
        let another = soft_forget(&rows[4]);
        let rebuilding = SpaceStatsHeader::ready(StatsBank::A)
            .with_control(
                StatsBank::B,
                ControlState::Rebuilding {
                    attempt: 1,
                    next: 0,
                    bytes: 0,
                },
            )
            .unwrap();
        let txn = db.begin_write().unwrap();
        write_control(
            &mut txn.open_table(SPACE_STATS_TABLE).unwrap(),
            scope(),
            rebuilding,
        )
        .unwrap();
        txn.commit().unwrap();
        for (before, after) in [
            (&superseded, Some(&forgotten)),
            (&rows[2], Some(&restored)),
            (&rows[3], Some(&reclaim)),
            (&rows[4], Some(&another)),
            (&restored, Some(&rows[2])),
            (&forgotten, Some(&hard)),
            (&reclaim, None),
        ] {
            let txn = db.begin_write().unwrap();
            write_row(&txn, Some(before), after).unwrap();
            txn.commit().unwrap();
            assert_matches_records(&db);
        }
        let txn = db.begin_write().unwrap();
        write_control(
            &mut txn.open_table(SPACE_STATS_TABLE).unwrap(),
            scope(),
            SpaceStatsHeader::default(),
        )
        .unwrap();
        write_row(&txn, Some(&another), Some(&rows[4])).unwrap();
        txn.commit().unwrap();
        assert_matches_records(&db);

        let txn = db.begin_write().unwrap();
        assert!(matches!(
            write_row(&txn, Some(&superseded), None),
            Err(SpaceStatsError::CorruptCardinality)
        ));
        txn.abort().unwrap();
        let read = db.begin_read().unwrap();
        assert!(read
            .open_table(MEMORIES_TABLE)
            .unwrap()
            .get(hard.memory_id_bytes)
            .unwrap()
            .unwrap()
            .value()
            .is_hard_forgotten());
        assert_matches_records(&db);

        let txn = db.begin_write().unwrap();
        txn.open_table(LIFECYCLE_COUNTS)
            .unwrap()
            .insert(MemoryLifecycleState::Forgotten.count_key(scope()), u64::MAX)
            .unwrap();
        assert!(matches!(
            write_row(&txn, Some(&rows[4]), Some(&another)),
            Err(SpaceStatsError::CorruptCardinality)
        ));
        txn.abort().unwrap();
        assert_matches_records(&db);
    }
}
