//! Write-transaction row primitives the entity lifecycle, reindex and
//! erasure paths share: a memory's mention citations, and the orphaning of
//! an entity whose name can no longer be recovered.

use crate::space_stats::GraphRowTable;
use brain_core::{EntityId, MemoryId};
use brain_storage::SpaceIdentity;
use redb::{ReadableTable, WriteTransaction};

use super::ops::{entity_identity_get_inside_wtxn, teardown_resolver_indexes, EntityOpError};
use crate::tables::entity::{flags, ENTITIES_TABLE};
use crate::tables::entity_mention::{
    citation_key_of_by_memory, mentions_of_memory_bounds, EntityKeys, MentionCitationKey,
    MentionStorageError, ENTITY_MENTIONS_BY_MEMORY_TABLE, ENTITY_MENTION_CITATIONS_TABLE,
    NO_NAME_TAG,
};
use crate::tables::scope::RowScope;

/// Every mention row one memory cites in one scope, with its key.
pub fn memory_mention_keys(
    wtxn: &WriteTransaction,
    scope: RowScope,
    memory_id: MemoryId,
) -> Result<Vec<(EntityId, MentionCitationKey)>, EntityOpError> {
    let index = wtxn.open_table(ENTITY_MENTIONS_BY_MEMORY_TABLE)?;
    let citations = wtxn.open_table(ENTITY_MENTION_CITATIONS_TABLE)?;
    let (lo, hi) = mentions_of_memory_bounds(scope, memory_id);
    let mut out = Vec::new();
    for entry in index.range(lo..=hi)? {
        let (k, _) = entry?;
        let citation_key = citation_key_of_by_memory(k.value());
        let Some(citation) = citations.get(&citation_key)?.map(|guard| guard.value()) else {
            return Err(EntityOpError::MentionIndexCorrupt);
        };
        if citation.key() != citation_key
            || citation.scope() != scope
            || citation.memory_id() != memory_id
        {
            return Err(EntityOpError::MentionIndexCorrupt);
        }
        out.push((citation.entity_id(), citation_key));
    }
    Ok(out)
}

/// Set or clear the archive flag on one mention. Returns whether the row
/// existed.
pub fn set_mention_archived(
    wtxn: &WriteTransaction,
    scope: RowScope,
    key: MentionCitationKey,
    archived: bool,
) -> Result<bool, EntityOpError> {
    if key.0 != scope.namespace_id || key.1 != scope.space_id_bytes {
        return Err(EntityOpError::MentionIndexCorrupt);
    }
    Ok(crate::tables::entity_mention::set_citation_archived(
        wtxn, key, archived,
    )?)
}

/// Read the generation that owns this transaction's space records.
#[cfg(target_os = "linux")]
pub fn mention_records_identity(
    wtxn: &WriteTransaction,
    scope: RowScope,
) -> Result<Option<SpaceIdentity>, MentionStorageError> {
    use crate::{MetadataDbError, PublishedSpaceRecords, SpaceRecordsError};

    let Some(identity) =
        PublishedSpaceRecords::read_records_owner(wtxn).map_err(|error| match error {
            SpaceRecordsError::Metadata(MetadataDbError::Storage(error)) => error.into(),
            SpaceRecordsError::Metadata(MetadataDbError::Table(error)) => error.into(),
            SpaceRecordsError::MissingOwnerRecord | SpaceRecordsError::OwnerRecordFormat(_) => {
                MentionStorageError::InvalidRecordsOwner
            }
            other => redb::StorageError::Io(std::io::Error::other(other)).into(),
        })?
    else {
        return Ok(None);
    };
    if identity.space() != scope.space()
        || wtxn
            .open_table(crate::tables::space::SPACES_TABLE)?
            .get(crate::tables::space::space_key(
                scope.namespace_id,
                scope.space_id_bytes,
            ))?
            .is_none()
    {
        return Err(MentionStorageError::ScopeMismatch);
    }
    Ok(Some(identity))
}

#[cfg(not(target_os = "linux"))]
pub fn mention_records_identity(
    _wtxn: &WriteTransaction,
    _scope: RowScope,
) -> Result<Option<SpaceIdentity>, MentionStorageError> {
    Ok(None)
}

/// Physically remove one mention and its two enumeration index rows.
pub fn remove_mention(
    wtxn: &WriteTransaction,
    scope: RowScope,
    identity: Option<SpaceIdentity>,
    key: MentionCitationKey,
) -> Result<bool, EntityOpError> {
    Ok(
        crate::tables::entity_mention::remove_citation(wtxn, scope, identity, key)?
            .citation_removed,
    )
}

/// Mark an entity `ORPHANED` and destroy the name-derived structure that
/// carried its name: the identity tag, every alias tag, every trigram and
/// the vector.
///
/// The tag goes at phase 1 rather than at collection. A row with no
/// recoverable mention can never be named again, so a tag still sitting
/// on it is residue with no function — and a tag is the one name-derived
/// field no key destruction reaches.
pub fn mark_orphaned(
    wtxn: &WriteTransaction,
    keys: &dyn EntityKeys,
    entity_id: EntityId,
) -> Result<(), EntityOpError> {
    let Some(row) = entity_identity_get_inside_wtxn(wtxn, entity_id)? else {
        return Ok(());
    };
    teardown_resolver_indexes(wtxn, keys, &row)?;
    let mut next = row;
    next.flags |= flags::ORPHANED;
    next.name_tag = NO_NAME_TAG;
    let mut t = wtxn.open_table(ENTITIES_TABLE)?;
    t.put_graph_row(wtxn, &next.entity_id_bytes, &next)?;
    Ok(())
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;
    use crate::db::SPACE_RECORDS_OWNER_TABLE;
    use crate::tables::space::{space_key, SpaceMetadata, SPACES_TABLE};
    use crate::MetadataDb;

    #[test]
    fn memories_count_entities_mention_owner_refuses() {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("records.redb")).unwrap();
        let wtxn = db.write_txn().unwrap();
        let scope = RowScope::from_bytes(1, [5; 16]);
        wtxn.open_table(SPACES_TABLE)
            .unwrap()
            .insert(
                space_key(scope.namespace_id, scope.space_id_bytes),
                SpaceMetadata::new(1, String::new(), None),
            )
            .unwrap();

        wtxn.open_table(SPACE_RECORDS_OWNER_TABLE)
            .unwrap()
            .insert("unrelated", [0u8; 0].as_slice())
            .unwrap();
        assert!(matches!(
            mention_records_identity(&wtxn, scope),
            Err(MentionStorageError::InvalidRecordsOwner)
        ));

        wtxn.open_table(SPACE_RECORDS_OWNER_TABLE)
            .unwrap()
            .insert("generation", [0; 63].as_slice())
            .unwrap();
        assert!(matches!(
            mention_records_identity(&wtxn, scope),
            Err(MentionStorageError::InvalidRecordsOwner)
        ));

        wtxn.open_table(SPACE_RECORDS_OWNER_TABLE)
            .unwrap()
            .insert(
                "generation",
                [[1; 16], [2; 16], [3; 16], [4; 16]].as_flattened(),
            )
            .unwrap();
        assert!(matches!(
            mention_records_identity(&wtxn, scope),
            Err(MentionStorageError::ScopeMismatch)
        ));
    }
}
