use brain_core::nodes::relation::ValidityInterval;
use redb::{ReadableTable, StorageError, WriteTransaction};

use crate::entity::subject_names::SUBJECT_NAMES_TABLE;
use crate::snapshot::{version_storage_error, GraphVersionEdits};
use crate::tables::entity::{
    EntityVersion, ENTITIES_TABLE, ENTITY_ALIAS_TAGS_TABLE, ENTITY_BY_NAME_TAG_TABLE,
    ENTITY_DESCRIPTION_KEYS_TABLE,
};
use crate::tables::memory::{MemoryVersion, MEMORIES_TABLE};
use crate::tables::open_reference::OPEN_REFERENCE_KEYS_TABLE;
use crate::tables::relation::{RelationVersion, RELATION_METADATA_TABLE};
use crate::{
    RecordStamp, RowScope, VersionDisposition, VersionRow, VersionStoreError, VersionWriter,
};

pub fn publish_graph_versions(
    txn: &WriteTransaction,
    scope: RowScope,
    record: RecordStamp,
    writer: &mut VersionWriter<'_>,
) -> Result<(), StorageError> {
    let ns = scope.namespace_id;
    let space = scope.space_id_bytes;
    let relations = txn
        .open_table(RELATION_METADATA_TABLE)
        .map_err(version_storage_error)?;
    let entities = txn
        .open_table(ENTITIES_TABLE)
        .map_err(version_storage_error)?;
    let names = txn
        .open_table(ENTITY_BY_NAME_TAG_TABLE)
        .map_err(version_storage_error)?;
    let aliases = txn
        .open_table(ENTITY_ALIAS_TAGS_TABLE)
        .map_err(version_storage_error)?;
    let subject_names = txn
        .open_table(SUBJECT_NAMES_TABLE)
        .map_err(version_storage_error)?;
    let descriptions = txn
        .open_table(ENTITY_DESCRIPTION_KEYS_TABLE)
        .map_err(version_storage_error)?;
    let open_references = txn
        .open_table(OPEN_REFERENCE_KEYS_TABLE)
        .map_err(version_storage_error)?;
    let missing = || version_storage_error(VersionStoreError::Corrupt("missing graph primary row"));
    GraphVersionEdits::publish(txn, scope, writer, |writer, key| {
        let disposition = match key {
            VersionRow::Memory(id) => {
                let rows = txn
                    .open_table(MEMORIES_TABLE)
                    .map_err(version_storage_error)?;
                let row = rows.get(id.to_be_bytes())?.ok_or_else(missing)?.value();
                if row.memory_id() != id || !scope.owns(row.namespace_id, row.space_id_bytes) {
                    return Err(version_storage_error(VersionStoreError::WrongScope));
                }
                return MemoryVersion::publish(writer, record, &row).map_err(version_storage_error);
            }
            VersionRow::Relation(id) => {
                let row = relations.get(id.to_bytes())?.ok_or_else(missing)?.value();
                if row.scope() != scope {
                    return Err(version_storage_error(VersionStoreError::WrongScope));
                }
                return RelationVersion::publish(writer, record, id, row)
                    .map_err(version_storage_error);
            }
            VersionRow::Entity(id) | VersionRow::EntityRedirect(id) => {
                let row = entities.get(id.to_bytes())?.ok_or_else(missing)?.value();
                if row.scope() != scope || row.entity_id() != id {
                    return Err(version_storage_error(VersionStoreError::WrongScope));
                }
                if key == VersionRow::Entity(id) {
                    return EntityVersion::publish(writer, record, &row)
                        .map_err(version_storage_error);
                }
                match row
                    .merged_into()
                    .filter(|_| !row.is_tombstoned() && !row.is_orphaned())
                {
                    Some(target) => VersionDisposition::Superseded {
                        by: VersionRow::Entity(target),
                    },
                    None => VersionDisposition::Tombstone { reason: 0 },
                }
            }
            VersionRow::EntityName {
                entity_type,
                name_tag,
                entity,
            } => {
                let present = names
                    .get((ns, space, entity_type.raw(), name_tag))?
                    .is_some_and(|id| id.value() == entity.to_bytes());
                membership(present)
            }
            VersionRow::Alias {
                entity_type,
                name_tag,
                entity,
            } => {
                let present = aliases
                    .get((ns, space, entity_type.raw(), name_tag, entity.to_bytes()))?
                    .is_some();
                membership(present)
            }
            VersionRow::SubjectName { name_tag, entity } => {
                let present = subject_names
                    .get((ns, space, name_tag, entity.to_bytes()))?
                    .is_some();
                membership(present)
            }
            VersionRow::DescriptionKey { name_tag, entity } => {
                let present = descriptions
                    .get((ns, space, name_tag, entity.to_bytes()))?
                    .is_some();
                membership(present)
            }
            VersionRow::OpenReference {
                kind,
                name_tag,
                entity,
            } => {
                let present = open_references
                    .get((ns, space, kind, name_tag, entity.to_bytes()))?
                    .is_some();
                membership(present)
            }
            _ => {
                return Err(version_storage_error(VersionStoreError::Corrupt(
                    "expected graph row",
                )))
            }
        };
        writer
            .put_changed(
                record,
                key,
                ValidityInterval::open_from(None),
                disposition,
                &[],
            )
            .map_err(version_storage_error)
    })
}

fn membership(present: bool) -> VersionDisposition {
    if present {
        VersionDisposition::Value
    } else {
        VersionDisposition::Tombstone { reason: 0 }
    }
}
