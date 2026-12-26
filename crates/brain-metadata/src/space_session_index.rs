//! A space generation's active memories, filed by session.
//!
//! The index holds one entry per active memory of the generation, keyed by
//! its session and then its memory id. A memory is filed when its ENCODE
//! commits, leaves the index when any FORGET deactivates it, and is filed
//! again when a RESTORE reactivates it. Each change commits in the write
//! transaction that changes the memory row, so a replayed record leaves the
//! same index as the live write.
//!
//! Selecting a session's memories reads only that session's entries, in
//! memory-id order.

use brain_core::{MemoryId, SessionId};
use brain_storage::wal::payload::MAX_SPACE_TRANSACTION_OPS;
use redb::{ReadTransaction, ReadableTable, TableDefinition, WriteTransaction};

use crate::space_stats::{IndexPrefix, PrefixWriter};
use crate::tables::memory::{MemoryMetadata, MEMORIES_TABLE};
use crate::RowScope;

const KEY_LEN: usize = 8 + 16;

/// `(session BE, memory id BE)` → `()`.
const SPACE_MEMORIES_BY_SESSION: TableDefinition<[u8; KEY_LEN], ()> =
    TableDefinition::new("__space_memories_by_session");

fn key(session: SessionId, memory: MemoryId) -> [u8; KEY_LEN] {
    let mut out = [0u8; KEY_LEN];
    out[..8].copy_from_slice(&session.raw().to_be_bytes());
    out[8..].copy_from_slice(&memory.to_be_bytes());
    out
}

fn memory_of(key: [u8; KEY_LEN]) -> MemoryId {
    let mut id = [0u8; 16];
    id.copy_from_slice(&key[8..]);
    MemoryId::from_be_bytes(id)
}

/// Create the index table, empty, in a store that lacks it.
pub fn materialize_space_session_index(wtxn: &WriteTransaction) -> Result<(), redb::TableError> {
    wtxn.open_table(SPACE_MEMORIES_BY_SESSION)?;
    Ok(())
}

fn set_membership(
    txn: &WriteTransaction,
    row: &MemoryMetadata,
    insert: bool,
) -> Result<(), redb::Error> {
    let session = SessionId(row.session_id);
    let scope = RowScope::new(row.namespace(), row.space_id());
    let key = key(session, row.memory_id());
    let mut members = txn.open_table(SPACE_MEMORIES_BY_SESSION)?;
    let existed = if insert {
        members.insert(key, ())?.is_some()
    } else {
        members.remove(key)?.is_some()
    };
    if existed != insert {
        PrefixWriter::open(txn)?.change(scope, IndexPrefix::Session(Some(session)), insert)?;
    }
    Ok(())
}

/// Drop a memory's session membership before removing its primary row.
pub fn remove_session_memory(
    txn: &WriteTransaction,
    row: &MemoryMetadata,
) -> Result<(), redb::Error> {
    set_membership(txn, row, false)
}

/// Bring the exact generation's session posting in line with the memory row.
pub fn refile_session_memory(txn: &WriteTransaction, memory: MemoryId) -> Result<(), redb::Error> {
    let row = txn
        .open_table(MEMORIES_TABLE)?
        .get(memory.to_be_bytes())?
        .map(|row| row.value());
    if let Some(row) = row {
        set_membership(txn, &row, row.is_active())?;
    }
    Ok(())
}

/// A transaction the session index is read through.
pub trait SessionIndexRead {
    /// Up to `limit` active memories of `session`, lowest memory id first, as
    /// this transaction sees them.
    ///
    /// # Errors
    /// Fails when the index cannot be read.
    fn session_memories_first_n(
        &self,
        session: SessionId,
        limit: usize,
    ) -> Result<Vec<MemoryId>, redb::Error>;
}

impl SessionIndexRead for WriteTransaction {
    fn session_memories_first_n(
        &self,
        session: SessionId,
        limit: usize,
    ) -> Result<Vec<MemoryId>, redb::Error> {
        first_n(&self.open_table(SPACE_MEMORIES_BY_SESSION)?, session, limit)
    }
}

impl SessionIndexRead for ReadTransaction {
    /// A store without the index files no memory.
    fn session_memories_first_n(
        &self,
        session: SessionId,
        limit: usize,
    ) -> Result<Vec<MemoryId>, redb::Error> {
        match self.open_table(SPACE_MEMORIES_BY_SESSION) {
            Ok(table) => first_n(&table, session, limit),
            Err(redb::TableError::TableDoesNotExist(_)) => Ok(Vec::new()),
            Err(error) => Err(error.into()),
        }
    }
}

fn first_n(
    table: &impl ReadableTable<[u8; KEY_LEN], ()>,
    session: SessionId,
    limit: usize,
) -> Result<Vec<MemoryId>, redb::Error> {
    let low = key(session, MemoryId::from_raw(0));
    let high = key(session, MemoryId::from_raw(u128::MAX));
    let mut out = Vec::with_capacity(limit.min(1024));
    for entry in table.range(low..=high)?.take(limit) {
        let (key, _) = entry?;
        out.push(memory_of(key.value()));
    }
    Ok(out)
}

/// Up to `limit` active memories of `session`, lowest memory id first, as
/// `txn` sees them.
///
/// # Errors
/// Fails when the index cannot be read.
pub fn session_memories_first_n(
    txn: &impl SessionIndexRead,
    session: SessionId,
    limit: usize,
) -> Result<Vec<MemoryId>, redb::Error> {
    txn.session_memories_first_n(session, limit)
}

/// The memories a session FORGET staged now names: the session's active
/// memories as `txn` sees them, lowest memory id first, at most `limit` and
/// at most [`MAX_SPACE_TRANSACTION_OPS`]. The list is strictly ascending; an
/// empty list means the session has nothing to forget and no member is
/// staged.
///
/// # Errors
/// Fails when the index cannot be read.
pub fn select_session_forget(
    txn: &impl SessionIndexRead,
    session: SessionId,
    limit: u16,
) -> Result<Vec<MemoryId>, redb::Error> {
    txn.session_memories_first_n(session, usize::from(limit).min(MAX_SPACE_TRANSACTION_OPS))
}

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use crate::tables::memory::{flags, MemoryMetadata};
    use crate::test_support::write_memory;
    use crate::RowScope;
    use brain_core::{NamespaceId, SpaceId};

    fn db() -> (tempfile::TempDir, crate::MetadataDb) {
        let dir = tempfile::tempdir().unwrap();
        let db = crate::MetadataDb::open(dir.path().join("records.redb")).unwrap();
        (dir, db)
    }

    fn id(slot: u64) -> MemoryId {
        MemoryId::pack(7, slot, 1)
    }

    fn set_row(txn: &WriteTransaction, memory: MemoryId, session: u64, active: bool) {
        let mut table = txn.open_table(MEMORIES_TABLE).unwrap();
        let mut row: MemoryMetadata = table.get(memory.to_be_bytes()).unwrap().unwrap().value();
        row.session_id = session;
        row.set_flag(flags::ACTIVE, active);
        table.insert(memory.to_be_bytes(), row).unwrap();
    }

    fn seed(txn: &WriteTransaction, memory: MemoryId, session: u64) {
        let scope = RowScope::new(NamespaceId(7), SpaceId::from([7; 16]));
        write_memory(txn, scope, memory).unwrap();
        set_row(txn, memory, session, true);
    }

    #[test]
    fn space_session_index_materializes_empty() {
        let (_dir, db) = db();
        let txn = db.write_txn().unwrap();
        assert!(session_memories_first_n(&txn, SessionId(1), 8)
            .unwrap()
            .is_empty());
    }

    #[test]
    fn space_session_index_files_only_active_rows_under_their_session() {
        let (_dir, db) = db();
        let txn = db.write_txn().unwrap();
        for (slot, session) in [(3, 1), (1, 1), (2, 2), (4, 1)] {
            seed(&txn, id(slot), session);
            refile_session_memory(&txn, id(slot)).unwrap();
        }
        refile_session_memory(&txn, id(99)).unwrap();
        assert_eq!(
            session_memories_first_n(&txn, SessionId(1), 8).unwrap(),
            vec![id(1), id(3), id(4)]
        );
        assert_eq!(
            session_memories_first_n(&txn, SessionId(2), 8).unwrap(),
            vec![id(2)]
        );
        assert!(session_memories_first_n(&txn, SessionId(0), 8)
            .unwrap()
            .is_empty());

        set_row(&txn, id(3), 1, false);
        refile_session_memory(&txn, id(3)).unwrap();
        assert_eq!(
            session_memories_first_n(&txn, SessionId(1), 8).unwrap(),
            vec![id(1), id(4)]
        );
        set_row(&txn, id(3), 1, true);
        refile_session_memory(&txn, id(3)).unwrap();
        refile_session_memory(&txn, id(3)).unwrap();
        assert_eq!(
            session_memories_first_n(&txn, SessionId(1), 8).unwrap(),
            vec![id(1), id(3), id(4)]
        );
    }

    #[test]
    fn space_session_index_first_n_stops_at_the_limit_and_the_session_edge() {
        let (_dir, db) = db();
        let txn = db.write_txn().unwrap();
        for slot in 0..5 {
            seed(&txn, id(slot), u64::MAX - 1);
            refile_session_memory(&txn, id(slot)).unwrap();
        }
        seed(&txn, id(9), u64::MAX);
        refile_session_memory(&txn, id(9)).unwrap();
        assert_eq!(
            session_memories_first_n(&txn, SessionId(u64::MAX - 1), 2).unwrap(),
            vec![id(0), id(1)]
        );
        assert_eq!(
            session_memories_first_n(&txn, SessionId(u64::MAX - 1), 100)
                .unwrap()
                .len(),
            5
        );
        assert_eq!(
            session_memories_first_n(&txn, SessionId(u64::MAX), 100).unwrap(),
            vec![id(9)]
        );
        assert!(session_memories_first_n(&txn, SessionId(u64::MAX - 1), 0)
            .unwrap()
            .is_empty());
    }

    #[test]
    fn space_session_index_selects_a_session_forget_from_a_read_or_write_txn() {
        let (_dir, db) = db();
        assert!(
            select_session_forget(&db.read_txn().unwrap(), SessionId(5), 10)
                .unwrap()
                .is_empty()
        );
        let txn = db.write_txn().unwrap();
        for slot in (0..1_005).rev() {
            seed(&txn, id(slot), 5);
            refile_session_memory(&txn, id(slot)).unwrap();
        }
        seed(&txn, id(2_000), 6);
        refile_session_memory(&txn, id(2_000)).unwrap();
        set_row(&txn, id(1), 5, false);
        refile_session_memory(&txn, id(1)).unwrap();
        assert_eq!(
            select_session_forget(&txn, SessionId(5), 3).unwrap(),
            vec![id(0), id(2), id(3)]
        );
        txn.commit().unwrap();

        let read = db.read_txn().unwrap();
        assert_eq!(
            select_session_forget(&read, SessionId(5), 3).unwrap(),
            vec![id(0), id(2), id(3)]
        );
        let full = select_session_forget(&read, SessionId(5), u16::MAX).unwrap();
        assert_eq!(full.len(), MAX_SPACE_TRANSACTION_OPS);
        assert!(full.windows(2).all(|pair| pair[0] < pair[1]));
        assert!(!full.contains(&id(1)));
        assert_eq!(full.last(), Some(&id(1_000)));
        assert_eq!(
            select_session_forget(&read, SessionId(6), 10).unwrap(),
            vec![id(2_000)]
        );
    }
}
