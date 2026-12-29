//! Durable scan positions for entity collection in a namespace store.

use brain_core::MemoryId;
use redb::{ReadTransaction, ReadableTable, TableDefinition, TableHandle, WriteTransaction};

use super::scope::RowScope;

type CursorTable = TableDefinition<'static, (), &'static [u8]>;

/// ## Layout
///
/// The single key `()` stores the last examined memory group as a
/// big-endian namespace ID, 16-byte space ID and 16-byte memory ID.
const GRACE_CURSOR: CursorTable = TableDefinition::new("entity_collect_grace_cursor");

/// ## Layout
///
/// The single key `()` stores the last visited phase-2 scope as a
/// big-endian namespace ID followed by a 16-byte space ID.
const PHASE2_CURSOR: CursorTable = TableDefinition::new("entity_collect_phase2_cursor");

/// Create both cursor tables as part of opening a namespace store.
pub fn materialize(wtxn: &WriteTransaction) -> Result<(), redb::TableError> {
    wtxn.open_table(GRACE_CURSOR)?;
    wtxn.open_table(PHASE2_CURSOR)?;
    Ok(())
}

/// Read the last examined memory group, if a grace scan has a checkpoint.
pub fn read_grace(rtxn: &ReadTransaction) -> Result<Option<(RowScope, MemoryId)>, redb::Error> {
    Ok(read::<36>(rtxn, GRACE_CURSOR)?.map(|bytes| {
        let (scope, memory) = bytes.split_at(20);
        (
            decode_scope(scope),
            MemoryId::from_be_bytes(memory.try_into().expect("16-byte memory ID")),
        )
    }))
}

/// Store the last examined memory group or clear it at the end of the scan.
pub fn write_grace(
    wtxn: &WriteTransaction,
    cursor: Option<(RowScope, MemoryId)>,
) -> Result<(), redb::Error> {
    let bytes = cursor.map(|(scope, memory)| {
        let mut bytes = [0; 36];
        bytes[..20].copy_from_slice(&encode_scope(scope));
        bytes[20..].copy_from_slice(&memory.to_be_bytes());
        bytes
    });
    write(
        wtxn,
        GRACE_CURSOR,
        bytes.as_ref().map(|bytes| bytes.as_slice()),
    )
}

/// Read the last visited phase-2 scope, if a checkpoint exists.
pub fn read_phase2(rtxn: &ReadTransaction) -> Result<Option<RowScope>, redb::Error> {
    Ok(read::<20>(rtxn, PHASE2_CURSOR)?.map(|bytes| decode_scope(&bytes)))
}

/// Store the last visited phase-2 scope or remove the checkpoint.
pub fn write_phase2(wtxn: &WriteTransaction, cursor: Option<RowScope>) -> Result<(), redb::Error> {
    let bytes = cursor.map(encode_scope);
    write(
        wtxn,
        PHASE2_CURSOR,
        bytes.as_ref().map(|bytes| bytes.as_slice()),
    )
}

fn encode_scope(scope: RowScope) -> [u8; 20] {
    let mut bytes = [0; 20];
    bytes[..4].copy_from_slice(&scope.namespace_id.to_be_bytes());
    bytes[4..].copy_from_slice(&scope.space_id_bytes);
    bytes
}

fn decode_scope(bytes: &[u8]) -> RowScope {
    let (namespace, space) = bytes.split_at(4);
    RowScope::from_bytes(
        u32::from_be_bytes(namespace.try_into().expect("4-byte namespace ID")),
        space.try_into().expect("16-byte space ID"),
    )
}

fn read<const N: usize>(
    rtxn: &ReadTransaction,
    definition: CursorTable,
) -> Result<Option<[u8; N]>, redb::Error> {
    let table = rtxn.open_table(definition)?;
    let Some(row) = table.get(&())? else {
        return Ok(None);
    };
    let bytes = row.value().try_into().map_err(|_| {
        redb::StorageError::Corrupted(format!("invalid {} value length", definition.name()))
    })?;
    Ok(Some(bytes))
}

fn write(
    wtxn: &WriteTransaction,
    definition: CursorTable,
    bytes: Option<&[u8]>,
) -> Result<(), redb::Error> {
    let mut table = wtxn.open_table(definition)?;
    if let Some(bytes) = bytes {
        table.insert(&(), bytes)?;
    } else {
        table.remove(&())?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use redb::ReadableDatabase;

    #[test]
    fn cursors_round_trip_clear_and_reject_malformed_values() {
        let dir = tempfile::tempdir().unwrap();
        let db = crate::MetadataDb::open(dir.path().join("test.redb")).unwrap();
        let grace = (RowScope::from_bytes(7, [0xAB; 16]), MemoryId::from_raw(42));
        let phase2 = RowScope::from_bytes(19, [0xBC; 16]);

        let read = db.db().begin_read().unwrap();
        assert_eq!(read_grace(&read).unwrap(), None);
        assert_eq!(read_phase2(&read).unwrap(), None);
        drop(read);

        let wtxn = db.db().begin_write().unwrap();
        write_grace(&wtxn, Some(grace)).unwrap();
        write_phase2(&wtxn, Some(phase2)).unwrap();
        wtxn.commit().unwrap();
        let read = db.db().begin_read().unwrap();
        assert_eq!(read_grace(&read).unwrap(), Some(grace));
        assert_eq!(read_phase2(&read).unwrap(), Some(phase2));
        drop(read);

        let wtxn = db.db().begin_write().unwrap();
        write_grace(&wtxn, None).unwrap();
        write_phase2(&wtxn, None).unwrap();
        wtxn.commit().unwrap();
        let read = db.db().begin_read().unwrap();
        assert_eq!(read_grace(&read).unwrap(), None);
        assert_eq!(read_phase2(&read).unwrap(), None);
        drop(read);

        let wtxn = db.db().begin_write().unwrap();
        for definition in [GRACE_CURSOR, PHASE2_CURSOR] {
            wtxn.open_table(definition)
                .unwrap()
                .insert(&(), [0].as_slice())
                .unwrap();
        }
        wtxn.commit().unwrap();
        let read = db.db().begin_read().unwrap();
        assert!(matches!(read_grace(&read), Err(redb::Error::Corrupted(_))));
        assert!(matches!(read_phase2(&read), Err(redb::Error::Corrupted(_))));
    }
}
