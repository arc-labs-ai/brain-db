//! Sealed caller attribution for a memory.

use brain_core::MemoryId;
use brain_protocol::ops::memory::MemorySourceWire;
use redb::{ReadTransaction, ReadableTable, TableDefinition, WriteTransaction};
use zeroize::Zeroizing;

use super::entity_mention::SubjectDataKeys;
use super::memory::MemorySubject;
use super::memory_payload::{
    self, encode_sealed_payload, keying_before_the_row, MemoryPayload, MemoryPayloadClass,
    MemoryPayloadError,
};
use super::scope::RowScope;

pub const MEMORY_SOURCE_TABLE: TableDefinition<'static, [u8; 16], MemoryPayload> =
    TableDefinition::new("memory_source");

#[derive(Debug, thiserror::Error)]
pub enum MemorySourceError {
    #[error(transparent)]
    Payload(#[from] MemoryPayloadError),
    #[error("memory source table: {0}")]
    Table(#[from] redb::TableError),
    #[error("memory source storage: {0}")]
    Storage(#[from] redb::StorageError),
    #[error("memory source encoding: {0}")]
    Encode(#[from] ciborium::ser::Error<std::io::Error>),
    #[error("memory source decoding: {0}")]
    Decode(#[from] ciborium::de::Error<std::io::Error>),
}

/// Seal caller attribution for the WAL using the memory row's payload key.
pub fn seal_encode_source(
    keys: Option<&dyn SubjectDataKeys>,
    scope: RowScope,
    id: MemoryId,
    subject: Option<MemorySubject>,
    source: &MemorySourceWire,
) -> Result<Vec<u8>, MemorySourceError> {
    if source.client_request_id.is_none() && source.key_id.is_none() {
        return Ok(Vec::new());
    }
    let keying = keying_before_the_row(scope, id, subject)?;
    let mut plaintext = Zeroizing::new(Vec::new());
    ciborium::ser::into_writer(source, &mut *plaintext)?;
    let sealed = memory_payload::seal(keys, &keying, MemoryPayloadClass::Source, &plaintext)?;
    Ok(encode_sealed_payload(scope, &sealed))
}

/// Seal source attribution using the key named by the memory row in this transaction.
pub fn put_memory_source(
    wtxn: &WriteTransaction,
    keys: Option<&dyn SubjectDataKeys>,
    scope: RowScope,
    id: MemoryId,
    source: &MemorySourceWire,
) -> Result<(), MemorySourceError> {
    let keying = memory_payload::keying_in_write(wtxn, scope, id)?;
    let id = id.to_be_bytes();
    let mut table = wtxn.open_table(MEMORY_SOURCE_TABLE)?;
    if keying.subject().is_none()
        && table
            .get(id)?
            .is_some_and(|stored| matches!(stored.value(), MemoryPayload::Subject(_)))
    {
        return Err(MemoryPayloadError::SubjectUnnamed.into());
    }

    let mut plaintext = Zeroizing::new(Vec::new());
    ciborium::ser::into_writer(source, &mut *plaintext)?;
    let sealed = memory_payload::seal(keys, &keying, MemoryPayloadClass::Source, &plaintext)?;
    table.insert(id, sealed)?;
    Ok(())
}

/// Open attribution for a memory in the given scope.
pub fn get_memory_source(
    rtxn: &ReadTransaction,
    keys: Option<&dyn SubjectDataKeys>,
    scope: RowScope,
    id: MemoryId,
) -> Result<Option<MemorySourceWire>, MemorySourceError> {
    let keying = memory_payload::keying(rtxn, scope, id)?;
    let table = rtxn.open_table(MEMORY_SOURCE_TABLE)?;
    let Some(stored) = table.get(id.to_be_bytes())? else {
        return Ok(None);
    };
    let plaintext =
        memory_payload::open(keys, &keying, MemoryPayloadClass::Source, &stored.value())?;
    Ok(Some(ciborium::de::from_reader(plaintext.as_slice())?))
}

/// Remove attribution for a memory already admitted for hard deletion.
pub fn purge_memory_source(
    wtxn: &WriteTransaction,
    id: MemoryId,
) -> Result<bool, MemorySourceError> {
    let mut table = wtxn.open_table(MEMORY_SOURCE_TABLE)?;
    let removed = table.remove(id.to_be_bytes())?.is_some();
    Ok(removed)
}

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use crate::tables::entity_mention::InMemoryEntityKeys;
    use crate::tables::memory::{MemoryMetadata, MEMORIES_TABLE};
    use brain_core::{MemoryKind, NamespaceId, SessionId, SpaceId, TrustTier};
    use redb::ReadableDatabase;

    fn source_fixture(
        db: &redb::Database,
        keys: &InMemoryEntityKeys,
    ) -> (RowScope, MemoryId, MemorySourceWire) {
        let space = SpaceId::new();
        let namespace = NamespaceId::from(7);
        let scope = RowScope::new(namespace, space);
        let id = MemoryId::pack(7, 2, 1);
        let row = MemoryMetadata::new_active(
            id,
            namespace,
            space,
            SessionId(3),
            2,
            1,
            None,
            TrustTier::Observed,
            MemoryKind::Episodic,
            [0; 16],
            0.5,
            4,
            1,
        );
        let source = MemorySourceWire {
            client_request_id: Some("caller-correlation-id".to_owned().try_into().unwrap()),
            key_id: Some([0x47; 16]),
        };
        let wtxn = db.begin_write().unwrap();
        wtxn.open_table(MEMORIES_TABLE)
            .unwrap()
            .insert(id.to_be_bytes(), row)
            .unwrap();
        put_memory_source(&wtxn, Some(keys), scope, id, &source).unwrap();
        wtxn.commit().unwrap();
        (scope, id, source)
    }

    #[test]
    fn memories_source_table_seals_and_opens() {
        let dir = tempfile::tempdir().unwrap();
        let db = crate::tables::fresh_db(&dir);
        let keys = InMemoryEntityKeys::new([0x51; 32]);
        let (scope, id, source) = source_fixture(&db, &keys);

        let rtxn = db.begin_read().unwrap();
        assert_eq!(
            get_memory_source(&rtxn, Some(&keys), scope, id).unwrap(),
            Some(source)
        );
        assert!(matches!(
            get_memory_source(&rtxn, None, scope, id),
            Err(MemorySourceError::Payload(MemoryPayloadError::NoSpaceKey))
        ));
        let other_scope = RowScope::new(NamespaceId::from(7), SpaceId::new());
        assert!(matches!(
            get_memory_source(&rtxn, Some(&keys), other_scope, id),
            Err(MemorySourceError::Payload(MemoryPayloadError::NoRow))
        ));
        drop(rtxn);

        let wtxn = db.begin_write().unwrap();
        assert!(purge_memory_source(&wtxn, id).unwrap());
        assert!(!purge_memory_source(&wtxn, id).unwrap());
        wtxn.commit().unwrap();
        let rtxn = db.begin_read().unwrap();
        assert_eq!(
            get_memory_source(&rtxn, Some(&keys), scope, id).unwrap(),
            None
        );
    }

    #[test]
    fn memories_source_seal_refuses_other_class() {
        let dir = tempfile::tempdir().unwrap();
        let db = crate::tables::fresh_db(&dir);
        let keys = InMemoryEntityKeys::new([0x51; 32]);
        let (scope, id, _) = source_fixture(&db, &keys);
        let rtxn = db.begin_read().unwrap();
        let table = rtxn.open_table(MEMORY_SOURCE_TABLE).unwrap();
        let sealed = table.get(id.to_be_bytes()).unwrap().unwrap().value();
        let keying = memory_payload::keying(&rtxn, scope, id).unwrap();
        for class in [
            MemoryPayloadClass::Text,
            MemoryPayloadClass::SourceContext,
            MemoryPayloadClass::Artifacts,
            MemoryPayloadClass::Vector,
        ] {
            assert_eq!(
                memory_payload::open(Some(&keys), &keying, class, &sealed).unwrap_err(),
                MemoryPayloadError::Unreadable
            );
        }
    }
}
