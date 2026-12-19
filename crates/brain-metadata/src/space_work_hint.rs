//! The namespace control store's record of spaces whose generation holds
//! queued work: one bit per kind of pending work, the instant each bit was
//! first set, and the last known length of the space's derivation queue.
//!
//! A row exists only while at least one bit is set. A derivation backlog is
//! nonzero only while the derivation bit is set. Boot reads every row without
//! opening any space.

use brain_core::SpaceId;
use redb::{ReadTransaction, ReadableTable, TableDefinition, WriteTransaction};

const WORK_PENDING: TableDefinition<[u8; 16], [u8; HINT_LEN]> =
    TableDefinition::new("__space_work_pending");
const KINDS: usize = SpaceWork::ALL.len();
const HINT_LEN: usize = 1 + 8 * KINDS + 8;

/// A kind of queued work a space generation can hold.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum SpaceWork {
    /// Memories waiting for extraction and derivation.
    Derivation,
    /// Memories waiting for derived similarity and temporal edges.
    Links,
    /// Entities waiting for an embedding of their canonical name.
    EntityVectors,
    /// Memories with a strong similarity edge, waiting for consolidation.
    Consolidation,
    /// Statements waiting for an embedding of their text.
    StatementVectors,
    /// Memories waiting for an embedding of their text.
    MemoryVectors,
}

impl SpaceWork {
    pub const ALL: [SpaceWork; 6] = [
        SpaceWork::Derivation,
        SpaceWork::Links,
        SpaceWork::EntityVectors,
        SpaceWork::Consolidation,
        SpaceWork::StatementVectors,
        SpaceWork::MemoryVectors,
    ];

    const fn bit(self) -> u8 {
        match self {
            SpaceWork::Derivation => 1 << 0,
            SpaceWork::Links => 1 << 1,
            SpaceWork::EntityVectors => 1 << 2,
            SpaceWork::Consolidation => 1 << 3,
            SpaceWork::StatementVectors => 1 << 4,
            SpaceWork::MemoryVectors => 1 << 5,
        }
    }

    const fn slot(self) -> usize {
        match self {
            SpaceWork::Derivation => 0,
            SpaceWork::Links => 1,
            SpaceWork::EntityVectors => 2,
            SpaceWork::Consolidation => 3,
            SpaceWork::StatementVectors => 4,
            SpaceWork::MemoryVectors => 5,
        }
    }
}

const KNOWN_BITS: u8 = SpaceWork::Derivation.bit()
    | SpaceWork::Links.bit()
    | SpaceWork::EntityVectors.bit()
    | SpaceWork::Consolidation.bit()
    | SpaceWork::StatementVectors.bit()
    | SpaceWork::MemoryVectors.bit();
const BACKLOG_AT: usize = 1 + 8 * KINDS;

#[derive(Debug, thiserror::Error)]
pub enum SpaceWorkHintError {
    #[error("a work hint instant must be nonzero")]
    ZeroInstant,
    #[error("work hint row for space {0:?} is corrupt")]
    Corruption(SpaceId),
    #[error("redb table: {0}")]
    Table(#[from] redb::TableError),
    #[error("redb storage: {0}")]
    Storage(#[from] redb::StorageError),
}

/// One space's pending work.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpaceWorkHint {
    pending: u8,
    since: [u64; KINDS],
    derivation_backlog: u64,
}

impl SpaceWorkHint {
    const EMPTY: Self = Self {
        pending: 0,
        since: [0; KINDS],
        derivation_backlog: 0,
    };

    pub fn is_pending(&self, kind: SpaceWork) -> bool {
        self.pending & kind.bit() != 0
    }

    /// The instant `kind` was first marked since it was last cleared.
    pub fn pending_since(&self, kind: SpaceWork) -> Option<u64> {
        self.is_pending(kind).then_some(self.since[kind.slot()])
    }

    /// The pending kinds, in [`SpaceWork::ALL`] order.
    pub fn kinds(&self) -> impl Iterator<Item = SpaceWork> + '_ {
        SpaceWork::ALL
            .into_iter()
            .filter(|kind| self.is_pending(*kind))
    }

    /// The last known number of memories in the space's derivation queue;
    /// zero when unknown or when no derivation is pending.
    pub fn derivation_backlog(&self) -> u64 {
        self.derivation_backlog
    }

    fn set(&mut self, kind: SpaceWork, at: u64) -> bool {
        if self.is_pending(kind) {
            return false;
        }
        self.pending |= kind.bit();
        self.since[kind.slot()] = at;
        true
    }

    fn unset(&mut self, kind: SpaceWork) -> bool {
        if !self.is_pending(kind) {
            return false;
        }
        self.pending &= !kind.bit();
        self.since[kind.slot()] = 0;
        if kind == SpaceWork::Derivation {
            self.derivation_backlog = 0;
        }
        true
    }

    fn encode(&self) -> [u8; HINT_LEN] {
        let mut out = [0u8; HINT_LEN];
        out[0] = self.pending;
        for (slot, since) in self.since.iter().enumerate() {
            let at = 1 + 8 * slot;
            out[at..at + 8].copy_from_slice(&since.to_be_bytes());
        }
        out[BACKLOG_AT..].copy_from_slice(&self.derivation_backlog.to_be_bytes());
        out
    }

    fn decode(space: SpaceId, bytes: [u8; HINT_LEN]) -> Result<Self, SpaceWorkHintError> {
        let word = |at: usize| {
            let mut b = [0u8; 8];
            b.copy_from_slice(&bytes[at..at + 8]);
            u64::from_be_bytes(b)
        };
        let hint = Self {
            pending: bytes[0],
            since: std::array::from_fn(|slot| word(1 + 8 * slot)),
            derivation_backlog: word(BACKLOG_AT),
        };
        let consistent = hint.pending != 0
            && hint.pending & !KNOWN_BITS == 0
            && SpaceWork::ALL
                .into_iter()
                .all(|kind| hint.is_pending(kind) == (hint.since[kind.slot()] != 0))
            && (hint.derivation_backlog == 0 || hint.is_pending(SpaceWork::Derivation));
        if !consistent {
            return Err(SpaceWorkHintError::Corruption(space));
        }
        Ok(hint)
    }
}

fn load(
    table: &impl ReadableTable<[u8; 16], [u8; HINT_LEN]>,
    space: SpaceId,
) -> Result<Option<SpaceWorkHint>, SpaceWorkHintError> {
    let key: [u8; 16] = space.into();
    table
        .get(key)?
        .map(|value| SpaceWorkHint::decode(space, value.value()))
        .transpose()
}

/// Writes `hint`, or removes the row when no bit remains.
fn store(
    table: &mut redb::Table<'_, [u8; 16], [u8; HINT_LEN]>,
    space: SpaceId,
    hint: &SpaceWorkHint,
) -> Result<(), SpaceWorkHintError> {
    let key: [u8; 16] = space.into();
    if hint.pending == 0 {
        table.remove(key)?;
    } else {
        table.insert(key, hint.encode())?;
    }
    Ok(())
}

/// Creates the work hint table in `wtxn`, so a read transaction finds it on
/// a fresh control store.
pub fn materialize_work_pending_table(wtxn: &WriteTransaction) -> Result<(), redb::TableError> {
    wtxn.open_table(WORK_PENDING)?;
    Ok(())
}

/// Marks `kind` pending for `space`. Returns `true` only when the bit is new;
/// an existing mark keeps its original instant.
pub fn work_pending_mark(
    txn: &WriteTransaction,
    space: SpaceId,
    kind: SpaceWork,
    at_unix_nanos: u64,
) -> Result<bool, SpaceWorkHintError> {
    if at_unix_nanos == 0 {
        return Err(SpaceWorkHintError::ZeroInstant);
    }
    let mut table = txn.open_table(WORK_PENDING)?;
    let mut hint = load(&table, space)?.unwrap_or(SpaceWorkHint::EMPTY);
    if !hint.set(kind, at_unix_nanos) {
        return Ok(false);
    }
    store(&mut table, space, &hint)?;
    Ok(true)
}

/// Marks derivation pending for `space` and adds `queued` memories to its
/// derivation backlog. Returns `true` only when the derivation bit is new.
pub fn derivation_backlog_add(
    txn: &WriteTransaction,
    space: SpaceId,
    queued: u64,
    at_unix_nanos: u64,
) -> Result<bool, SpaceWorkHintError> {
    if at_unix_nanos == 0 {
        return Err(SpaceWorkHintError::ZeroInstant);
    }
    let mut table = txn.open_table(WORK_PENDING)?;
    let mut hint = load(&table, space)?.unwrap_or(SpaceWorkHint::EMPTY);
    let fresh = hint.set(SpaceWork::Derivation, at_unix_nanos);
    hint.derivation_backlog = hint.derivation_backlog.saturating_add(queued);
    store(&mut table, space, &hint)?;
    Ok(fresh)
}

/// Records the derivation queue length read from the space's generation.
/// Zero clears the derivation bit; a nonzero length marks it at
/// `at_unix_nanos` when it was not already set.
pub fn derivation_backlog_set(
    txn: &WriteTransaction,
    space: SpaceId,
    observed: u64,
    at_unix_nanos: u64,
) -> Result<(), SpaceWorkHintError> {
    if at_unix_nanos == 0 {
        return Err(SpaceWorkHintError::ZeroInstant);
    }
    let mut table = txn.open_table(WORK_PENDING)?;
    let current = load(&table, space)?;
    if current.is_none() && observed == 0 {
        return Ok(());
    }
    let mut hint = current.unwrap_or(SpaceWorkHint::EMPTY);
    if observed == 0 {
        hint.unset(SpaceWork::Derivation);
    } else {
        hint.set(SpaceWork::Derivation, at_unix_nanos);
        hint.derivation_backlog = observed;
    }
    store(&mut table, space, &hint)
}

/// Clears `kind` for `space`, keeping every other bit. Clearing derivation
/// also zeroes the backlog. Returns `true` only when the bit was set.
pub fn work_pending_clear(
    txn: &WriteTransaction,
    space: SpaceId,
    kind: SpaceWork,
) -> Result<bool, SpaceWorkHintError> {
    let mut table = txn.open_table(WORK_PENDING)?;
    let Some(mut hint) = load(&table, space)? else {
        return Ok(false);
    };
    if !hint.unset(kind) {
        return Ok(false);
    }
    store(&mut table, space, &hint)?;
    Ok(true)
}

/// Removes every bit for a space that no longer exists, whatever its row
/// holds. Returns `true` only when a row was present.
pub fn work_pending_forget_space(
    txn: &WriteTransaction,
    space: SpaceId,
) -> Result<bool, SpaceWorkHintError> {
    let key: [u8; 16] = space.into();
    Ok(txn.open_table(WORK_PENDING)?.remove(key)?.is_some())
}

/// The pending work of `space`, or `None` when it has none.
pub fn work_pending_get(
    txn: &ReadTransaction,
    space: SpaceId,
) -> Result<Option<SpaceWorkHint>, SpaceWorkHintError> {
    load(&txn.open_table(WORK_PENDING)?, space)
}

/// At most `limit` spaces in space-id order strictly after `after`, each with
/// its hint. With `kind`, only spaces where `kind` is pending are returned,
/// and rows without it are read and skipped.
pub fn work_pending_list(
    txn: &ReadTransaction,
    kind: Option<SpaceWork>,
    after: Option<SpaceId>,
    limit: usize,
) -> Result<Vec<(SpaceId, SpaceWorkHint)>, SpaceWorkHintError> {
    if limit == 0 {
        return Ok(Vec::new());
    }
    let table = txn.open_table(WORK_PENDING)?;
    let range = match after {
        Some(space) => {
            let key: [u8; 16] = space.into();
            table.range((
                std::ops::Bound::Excluded(key),
                std::ops::Bound::<[u8; 16]>::Unbounded,
            ))?
        }
        None => table.iter()?,
    };
    let mut out = Vec::with_capacity(limit.min(64));
    for entry in range {
        let (key, value) = entry?;
        let space = SpaceId::from(key.value());
        let hint = SpaceWorkHint::decode(space, value.value())?;
        if kind.is_some_and(|kind| !hint.is_pending(kind)) {
            continue;
        }
        out.push((space, hint));
        if out.len() == limit {
            break;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn db() -> (tempfile::TempDir, crate::MetadataDb) {
        let dir = tempfile::tempdir().unwrap();
        let db = crate::MetadataDb::open(dir.path().join("control.redb")).unwrap();
        (dir, db)
    }

    fn space(b: u8) -> SpaceId {
        SpaceId::from([b; 16])
    }

    fn write<T>(db: &crate::MetadataDb, f: impl FnOnce(&WriteTransaction) -> T) -> T {
        let txn = db.write_txn().unwrap();
        let out = f(&txn);
        txn.commit().unwrap();
        out
    }

    fn get(db: &crate::MetadataDb, s: SpaceId) -> Option<SpaceWorkHint> {
        work_pending_get(&db.read_txn().unwrap(), s).unwrap()
    }

    fn list(db: &crate::MetadataDb, kind: Option<SpaceWork>) -> Vec<SpaceId> {
        work_pending_list(&db.read_txn().unwrap(), kind, None, usize::MAX)
            .unwrap()
            .into_iter()
            .map(|(s, _)| s)
            .collect()
    }

    #[test]
    fn space_work_hint_marks_each_bit_once_and_keeps_its_first_instant() {
        let (_dir, db) = db();
        let s = space(3);
        write(&db, |txn| {
            assert!(work_pending_mark(txn, s, SpaceWork::Links, 10).unwrap());
            assert!(!work_pending_mark(txn, s, SpaceWork::Links, 20).unwrap());
            assert!(work_pending_mark(txn, s, SpaceWork::Derivation, 30).unwrap());
        });
        assert!(!write(&db, |txn| work_pending_mark(
            txn,
            s,
            SpaceWork::Derivation,
            40
        )
        .unwrap()));
        let hint = get(&db, s).unwrap();
        assert_eq!(hint.pending_since(SpaceWork::Links), Some(10));
        assert_eq!(hint.pending_since(SpaceWork::Derivation), Some(30));
        assert_eq!(
            hint.kinds().collect::<Vec<_>>(),
            vec![SpaceWork::Derivation, SpaceWork::Links]
        );
        assert_eq!(hint.derivation_backlog(), 0);
    }

    #[test]
    fn space_work_hint_clearing_one_bit_keeps_the_other() {
        let (_dir, db) = db();
        let s = space(4);
        write(&db, |txn| {
            derivation_backlog_add(txn, s, 5, 7).unwrap();
            work_pending_mark(txn, s, SpaceWork::Links, 9).unwrap();
        });
        assert!(write(&db, |txn| work_pending_clear(
            txn,
            s,
            SpaceWork::Links
        )
        .unwrap()));
        let hint = get(&db, s).unwrap();
        assert!(!hint.is_pending(SpaceWork::Links));
        assert_eq!(hint.pending_since(SpaceWork::Derivation), Some(7));
        assert_eq!(hint.derivation_backlog(), 5);
        assert!(!write(&db, |txn| work_pending_clear(
            txn,
            s,
            SpaceWork::Links
        )
        .unwrap()));

        // Re-marking after a clear takes the new instant.
        write(&db, |txn| {
            work_pending_mark(txn, s, SpaceWork::Links, 11).unwrap()
        });
        assert_eq!(
            get(&db, s).unwrap().pending_since(SpaceWork::Links),
            Some(11)
        );

        assert!(write(&db, |txn| work_pending_clear(
            txn,
            s,
            SpaceWork::Derivation
        )
        .unwrap()));
        let hint = get(&db, s).unwrap();
        assert_eq!(hint.derivation_backlog(), 0);
        assert_eq!(hint.kinds().collect::<Vec<_>>(), vec![SpaceWork::Links]);

        // The last bit cleared removes the row.
        write(&db, |txn| {
            work_pending_clear(txn, s, SpaceWork::Links).unwrap()
        });
        assert_eq!(get(&db, s), None);
        assert!(list(&db, None).is_empty());
        assert!(!write(&db, |txn| work_pending_clear(
            txn,
            space(99),
            SpaceWork::Derivation
        )
        .unwrap()));
    }

    #[test]
    fn space_work_hint_entity_vectors_bit_is_independent_of_the_others() {
        let (_dir, db) = db();
        let (s, other) = (space(8), space(9));
        write(&db, |txn| {
            derivation_backlog_add(txn, s, 2, 3).unwrap();
            work_pending_mark(txn, s, SpaceWork::Links, 4).unwrap();
            assert!(work_pending_mark(txn, s, SpaceWork::EntityVectors, 5).unwrap());
            assert!(!work_pending_mark(txn, s, SpaceWork::EntityVectors, 6).unwrap());
            work_pending_mark(txn, other, SpaceWork::Links, 7).unwrap();
        });
        let hint = get(&db, s).unwrap();
        assert_eq!(hint.pending_since(SpaceWork::Derivation), Some(3));
        assert_eq!(hint.pending_since(SpaceWork::Links), Some(4));
        assert_eq!(hint.pending_since(SpaceWork::EntityVectors), Some(5));
        assert_eq!(hint.derivation_backlog(), 2);
        assert_eq!(
            hint.kinds().collect::<Vec<_>>(),
            vec![
                SpaceWork::Derivation,
                SpaceWork::Links,
                SpaceWork::EntityVectors
            ]
        );
        assert_eq!(list(&db, Some(SpaceWork::EntityVectors)), vec![s]);

        // Clearing the entity-vector bit keeps the others and their backlog.
        assert!(write(&db, |txn| work_pending_clear(
            txn,
            s,
            SpaceWork::EntityVectors
        )
        .unwrap()));
        let hint = get(&db, s).unwrap();
        assert!(!hint.is_pending(SpaceWork::EntityVectors));
        assert_eq!(hint.pending_since(SpaceWork::Derivation), Some(3));
        assert_eq!(hint.pending_since(SpaceWork::Links), Some(4));
        assert_eq!(hint.derivation_backlog(), 2);
        assert!(list(&db, Some(SpaceWork::EntityVectors)).is_empty());

        // Clearing the others leaves only the entity-vector bit.
        write(&db, |txn| {
            work_pending_mark(txn, s, SpaceWork::EntityVectors, 8).unwrap();
            work_pending_clear(txn, s, SpaceWork::Derivation).unwrap();
            work_pending_clear(txn, s, SpaceWork::Links).unwrap();
        });
        let hint = get(&db, s).unwrap();
        assert_eq!(
            hint.kinds().collect::<Vec<_>>(),
            vec![SpaceWork::EntityVectors]
        );
        assert_eq!(hint.pending_since(SpaceWork::EntityVectors), Some(8));
        assert_eq!(hint.derivation_backlog(), 0);
    }

    #[test]
    fn space_work_hint_consolidation_bit_has_its_own_slot_and_round_trips() {
        let (_dir, db) = db();
        let (s, other) = (space(10), space(11));
        write(&db, |txn| {
            work_pending_mark(txn, s, SpaceWork::EntityVectors, 4).unwrap();
            assert!(work_pending_mark(txn, s, SpaceWork::Consolidation, 6).unwrap());
            assert!(!work_pending_mark(txn, s, SpaceWork::Consolidation, 7).unwrap());
            work_pending_mark(txn, other, SpaceWork::Links, 8).unwrap();
        });
        let hint = get(&db, s).unwrap();
        assert_eq!(hint.pending_since(SpaceWork::Consolidation), Some(6));
        assert_eq!(hint.pending_since(SpaceWork::EntityVectors), Some(4));
        assert_eq!(
            hint.kinds().collect::<Vec<_>>(),
            vec![SpaceWork::EntityVectors, SpaceWork::Consolidation]
        );
        assert_eq!(list(&db, Some(SpaceWork::Consolidation)), vec![s]);
        let encoded = hint.encode();
        assert_eq!(encoded.len(), 1 + 8 * 6 + 8);
        assert_eq!(encoded[0], (1 << 2) | (1 << 3));
        assert_eq!(&encoded[1 + 8 * 3..1 + 8 * 4], &6u64.to_be_bytes());
        assert_eq!(SpaceWorkHint::decode(s, encoded).unwrap(), hint);

        // Clearing the consolidation bit keeps the entity-vector bit.
        assert!(write(&db, |txn| work_pending_clear(
            txn,
            s,
            SpaceWork::Consolidation
        )
        .unwrap()));
        let hint = get(&db, s).unwrap();
        assert_eq!(hint.pending_since(SpaceWork::Consolidation), None);
        assert_eq!(hint.pending_since(SpaceWork::EntityVectors), Some(4));
        assert!(list(&db, Some(SpaceWork::Consolidation)).is_empty());
    }

    #[test]
    fn space_work_hint_lists_per_bit_in_space_order_after_a_cursor() {
        let (_dir, db) = db();
        let (a, b, c) = (space(1), space(2), space(3));
        write(&db, |txn| {
            work_pending_mark(txn, c, SpaceWork::Links, 1).unwrap();
            work_pending_mark(txn, a, SpaceWork::Derivation, 2).unwrap();
            work_pending_mark(txn, b, SpaceWork::Links, 3).unwrap();
            work_pending_mark(txn, b, SpaceWork::Derivation, 4).unwrap();
        });
        assert_eq!(list(&db, None), vec![a, b, c]);
        assert_eq!(list(&db, Some(SpaceWork::Links)), vec![b, c]);
        assert_eq!(list(&db, Some(SpaceWork::Derivation)), vec![a, b]);
        let rtxn = db.read_txn().unwrap();
        let page = work_pending_list(&rtxn, Some(SpaceWork::Links), None, 1).unwrap();
        assert_eq!(page.len(), 1);
        assert_eq!(page[0].0, b);
        let next = work_pending_list(&rtxn, Some(SpaceWork::Links), Some(b), 8).unwrap();
        assert_eq!(next.iter().map(|(s, _)| *s).collect::<Vec<_>>(), vec![c]);
        assert!(work_pending_list(&rtxn, None, Some(c), 8)
            .unwrap()
            .is_empty());
        assert!(work_pending_list(&rtxn, None, None, 0).unwrap().is_empty());
    }

    #[test]
    fn space_work_hint_keeps_the_derivation_backlog_beside_the_bit() {
        let (_dir, db) = db();
        let s = space(5);
        assert!(write(&db, |txn| derivation_backlog_add(txn, s, 3, 100).unwrap()));
        assert!(!write(&db, |txn| derivation_backlog_add(txn, s, 2, 200).unwrap()));
        let hint = get(&db, s).unwrap();
        assert_eq!(hint.derivation_backlog(), 5);
        assert_eq!(hint.pending_since(SpaceWork::Derivation), Some(100));

        write(&db, |txn| derivation_backlog_set(txn, s, 1, 300).unwrap());
        assert_eq!(get(&db, s).unwrap().derivation_backlog(), 1);
        assert_eq!(
            get(&db, s).unwrap().pending_since(SpaceWork::Derivation),
            Some(100)
        );

        // An observed empty queue clears the bit and the backlog.
        write(&db, |txn| derivation_backlog_set(txn, s, 0, 400).unwrap());
        assert_eq!(get(&db, s), None);
        // Observing an empty queue of an unmarked space writes nothing.
        write(&db, |txn| {
            derivation_backlog_set(txn, space(6), 0, 400).unwrap()
        });
        assert_eq!(get(&db, space(6)), None);
        // Observing a queue of an unmarked space marks it.
        write(&db, |txn| {
            derivation_backlog_set(txn, space(6), 4, 500).unwrap()
        });
        let hint = get(&db, space(6)).unwrap();
        assert_eq!(hint.derivation_backlog(), 4);
        assert_eq!(hint.pending_since(SpaceWork::Derivation), Some(500));
    }

    #[test]
    fn space_work_hint_forgets_a_gone_space_and_refuses_a_zero_instant() {
        let (_dir, db) = db();
        let s = space(7);
        write(&db, |txn| {
            derivation_backlog_add(txn, s, 9, 1).unwrap();
            work_pending_mark(txn, s, SpaceWork::Links, 1).unwrap();
        });
        assert!(write(&db, |txn| work_pending_forget_space(txn, s).unwrap()));
        assert!(!write(&db, |txn| work_pending_forget_space(txn, s).unwrap()));
        assert_eq!(get(&db, s), None);
        let txn = db.write_txn().unwrap();
        assert!(matches!(
            work_pending_mark(&txn, s, SpaceWork::Links, 0),
            Err(SpaceWorkHintError::ZeroInstant)
        ));
        assert!(matches!(
            derivation_backlog_add(&txn, s, 1, 0),
            Err(SpaceWorkHintError::ZeroInstant)
        ));
        assert!(matches!(
            derivation_backlog_set(&txn, s, 1, 0),
            Err(SpaceWorkHintError::ZeroInstant)
        ));
    }

    #[test]
    fn space_work_hint_refuses_an_inconsistent_row() {
        let (_dir, db) = db();
        let valid = SpaceWorkHint {
            pending: SpaceWork::Derivation.bit(),
            since: [5, 0, 0, 0, 0, 0],
            derivation_backlog: 2,
        };
        let mut rows = vec![
            // No bit set.
            SpaceWorkHint::EMPTY.encode(),
            // A backlog without the derivation bit.
            SpaceWorkHint {
                pending: SpaceWork::Links.bit(),
                since: [0, 5, 0, 0, 0, 0],
                derivation_backlog: 1,
            }
            .encode(),
            // A set bit with no instant.
            SpaceWorkHint {
                pending: SpaceWork::Links.bit(),
                since: [0, 0, 0, 0, 0, 0],
                derivation_backlog: 0,
            }
            .encode(),
            // An instant for a clear bit.
            SpaceWorkHint {
                pending: SpaceWork::Links.bit(),
                since: [3, 5, 0, 0, 0, 0],
                derivation_backlog: 0,
            }
            .encode(),
        ];
        // An entity-vector instant without its bit.
        rows.push(
            SpaceWorkHint {
                pending: SpaceWork::Links.bit(),
                since: [0, 5, 9, 0, 0, 0],
                derivation_backlog: 0,
            }
            .encode(),
        );
        // The entity-vector bit with no instant.
        rows.push(
            SpaceWorkHint {
                pending: SpaceWork::EntityVectors.bit(),
                since: [0, 0, 0, 0, 0, 0],
                derivation_backlog: 0,
            }
            .encode(),
        );
        // A consolidation instant without its bit.
        rows.push(
            SpaceWorkHint {
                pending: SpaceWork::Links.bit(),
                since: [0, 5, 0, 9, 0, 0],
                derivation_backlog: 0,
            }
            .encode(),
        );
        // The consolidation bit with no instant.
        rows.push(
            SpaceWorkHint {
                pending: SpaceWork::Consolidation.bit(),
                since: [0, 0, 0, 0, 0, 0],
                derivation_backlog: 0,
            }
            .encode(),
        );
        let mut unknown = valid.encode();
        unknown[0] |= 1 << 7;
        rows.push(unknown);
        for (index, bytes) in rows.into_iter().enumerate() {
            let s = space(0x40 + index as u8);
            write(&db, |txn| {
                let key: [u8; 16] = s.into();
                txn.open_table(WORK_PENDING)
                    .unwrap()
                    .insert(key, bytes)
                    .unwrap();
            });
            assert!(
                matches!(
                    work_pending_get(&db.read_txn().unwrap(), s),
                    Err(SpaceWorkHintError::Corruption(found)) if found == s
                ),
                "row {index}"
            );
            write(&db, |txn| work_pending_forget_space(txn, s).unwrap());
        }
        assert_eq!(
            SpaceWorkHint::decode(space(1), valid.encode()).unwrap(),
            valid
        );
    }
}
