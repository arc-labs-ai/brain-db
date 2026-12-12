//! Durable edge reconciliation position in a namespace store.
//!
//! ## Layout
//!
//! A single row uses the key `()`. Its 17-byte value contains format version
//! `1` followed by the 16-byte big-endian `MemoryId` of the last memory the
//! edge walk completed.
//!
//! A missing row, wrong length, or unknown version reads as `None` and starts
//! a new walk. The end of a walk removes the row.

use brain_core::MemoryId;
use redb::{ReadTransaction, ReadableTable, TableDefinition, WriteTransaction};

pub const COUNTER_RECONCILE_CURSOR_TABLE: TableDefinition<'static, (), &'static [u8]> =
    TableDefinition::new("counter_reconcile_cursor");

const FORMAT_VERSION: u8 = 1;

/// Read the last completed memory. A missing or malformed checkpoint starts a new walk.
pub fn read(rtxn: &ReadTransaction) -> Result<Option<MemoryId>, redb::Error> {
    let table = rtxn.open_table(COUNTER_RECONCILE_CURSOR_TABLE)?;
    let cursor = table.get(&())?.and_then(|row| {
        let (&version, bytes) = row.value().split_first()?;
        let bytes = bytes.try_into().ok()?;
        (version == FORMAT_VERSION).then(|| MemoryId::from_be_bytes(bytes))
    });
    Ok(cursor)
}

/// Checkpoint a completed chunk in its repair transaction. End of walk clears the checkpoint.
pub fn write(wtxn: &WriteTransaction, cursor: Option<MemoryId>) -> Result<(), redb::Error> {
    let mut table = wtxn.open_table(COUNTER_RECONCILE_CURSOR_TABLE)?;
    if let Some(cursor) = cursor {
        let mut encoded = [FORMAT_VERSION; 17];
        encoded[1..].copy_from_slice(&cursor.to_be_bytes());
        table.insert(&(), encoded.as_slice())?;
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
    fn invalid_rows_read_as_no_cursor() {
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

        for invalid in [[2; 17].as_slice(), [FORMAT_VERSION; 5].as_slice(), &[]] {
            let wtxn = db.begin_write().unwrap();
            wtxn.open_table(COUNTER_RECONCILE_CURSOR_TABLE)
                .unwrap()
                .insert(&(), invalid)
                .unwrap();
            wtxn.commit().unwrap();
            assert_eq!(read(&db.begin_read().unwrap()).unwrap(), None);
        }
    }
}
