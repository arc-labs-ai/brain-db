//! Durable edge reconciliation position in a namespace store.
//!
//! ## Layout
//!
//! The single row uses key `()` and stores the 16-byte big-endian
//! `MemoryId` of the last memory the edge walk completed.
//! The end of a walk removes the row.

use brain_core::MemoryId;
use redb::{ReadTransaction, ReadableTable, TableDefinition, WriteTransaction};

pub const COUNTER_RECONCILE_CURSOR_TABLE: TableDefinition<'static, (), &'static [u8]> =
    TableDefinition::new("counter_reconcile_cursor");

/// Read the last completed memory. An absent row starts a walk.
pub fn read(rtxn: &ReadTransaction) -> Result<Option<MemoryId>, redb::Error> {
    let table = rtxn.open_table(COUNTER_RECONCILE_CURSOR_TABLE)?;
    let Some(row) = table.get(&())? else {
        return Ok(None);
    };
    let bytes = row.value().try_into().map_err(|_| {
        redb::StorageError::Corrupted("invalid counter reconcile cursor length".into())
    })?;
    Ok(Some(MemoryId::from_be_bytes(bytes)))
}

/// Checkpoint a completed chunk in its repair transaction. End of walk clears the checkpoint.
pub fn write(wtxn: &WriteTransaction, cursor: Option<MemoryId>) -> Result<(), redb::Error> {
    let mut table = wtxn.open_table(COUNTER_RECONCILE_CURSOR_TABLE)?;
    if let Some(cursor) = cursor {
        table.insert(&(), cursor.to_be_bytes().as_slice())?;
    } else {
        table.remove(&())?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use redb::ReadableDatabase;
    use tempfile::TempDir;

    #[test]
    fn cursor_round_trips_and_refuses_invalid_lengths() {
        let dir = TempDir::new().unwrap();
        let db = redb::Database::create(dir.path().join("test.redb")).unwrap();
        let id = MemoryId::from_be_bytes([0xAB; 16]);

        let wtxn = db.begin_write().unwrap();
        write(&wtxn, Some(id)).unwrap();
        wtxn.commit().unwrap();
        assert_eq!(read(&db.begin_read().unwrap()).unwrap(), Some(id));

        let wtxn = db.begin_write().unwrap();
        write(&wtxn, None).unwrap();
        wtxn.commit().unwrap();
        assert_eq!(read(&db.begin_read().unwrap()).unwrap(), None);

        for invalid in [[0; 17].as_slice(), [0; 15].as_slice(), &[]] {
            let wtxn = db.begin_write().unwrap();
            wtxn.open_table(COUNTER_RECONCILE_CURSOR_TABLE)
                .unwrap()
                .insert(&(), invalid)
                .unwrap();
            wtxn.commit().unwrap();
            assert!(matches!(
                read(&db.begin_read().unwrap()),
                Err(redb::Error::Corrupted(_))
            ));
        }
    }
}
