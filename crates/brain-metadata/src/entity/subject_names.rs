//! Type-independent, space-scoped lookup of indexed entity spellings.

use brain_core::{EntityId, EntityTypeId};
use redb::{ReadTransaction, ReadableTable, TableDefinition, WriteTransaction};

use super::ops::{normalize_name, EntityOpError};
use super::rotation::TagSnapshot;
use crate::tables::entity_mention::{MentionKeyError, NameTag, NameTagKey, TagGeneration};
use crate::tables::scope::RowScope;

pub type SubjectNameKey = (u32, [u8; 16], NameTag, [u8; 16]);
pub const SUBJECT_NAMES_TABLE: TableDefinition<'static, SubjectNameKey, ()> =
    TableDefinition::new("subject_names");

pub type SubjectNameByEntityKey = (u32, [u8; 16], [u8; 16], NameTag);
pub const SUBJECT_NAMES_BY_ENTITY_TABLE: TableDefinition<'static, SubjectNameByEntityKey, ()> =
    TableDefinition::new("subject_names_by_entity");

/// The entity-type cursor issues ids from 1, so 0 names no registered type
/// and a tag under it never equals a per-type tag.
const TYPE_FREE_NAME_TAG_TYPE: u32 = 0;

pub fn subject_name_tag(
    keys: &(impl NameTagKey + ?Sized),
    generation: TagGeneration,
    spelling: &str,
) -> Result<Option<NameTag>, MentionKeyError> {
    subject_name_tag_normalized(keys, generation, &normalize_name(spelling))
}

/// Tags NFC, lowercased, single-space-joined text. For text `t`, the tag of
/// its folded form equals `subject_name_tag(keys, generation, t)`.
pub fn subject_name_tag_normalized(
    keys: &(impl NameTagKey + ?Sized),
    generation: TagGeneration,
    folded: &str,
) -> Result<Option<NameTag>, MentionKeyError> {
    if folded.is_empty() {
        return Ok(None);
    }
    Ok(Some(keys.name_tag(
        generation,
        EntityTypeId::from(TYPE_FREE_NAME_TAG_TYPE),
        folded,
    )?))
}

pub fn index_subject_name(
    wtxn: &WriteTransaction,
    keys: &(impl NameTagKey + ?Sized),
    scope: RowScope,
    entity: EntityId,
    spelling: &str,
) -> Result<(), EntityOpError> {
    let Some(tag) = subject_name_tag(keys, wtxn.tag_generation(scope)?, spelling)? else {
        return Ok(());
    };
    let ns = scope.namespace_id;
    let space = scope.space_id_bytes;
    let entity = entity.to_bytes();
    let mut forward = wtxn.open_table(SUBJECT_NAMES_TABLE)?;
    let mut reverse = wtxn.open_table(SUBJECT_NAMES_BY_ENTITY_TABLE)?;
    if forward.insert((ns, space, tag, entity), ())?.is_none() {
        track(wtxn, scope, tag, EntityId::from_bytes(entity))?;
    }
    reverse.insert((ns, space, entity, tag), ())?;
    drop((forward, reverse));
    super::stated_aliases::confirm_spelling(wtxn, scope, EntityId::from_bytes(entity), tag)
}

pub fn unindex_subject_names(
    wtxn: &WriteTransaction,
    scope: RowScope,
    entity: EntityId,
) -> Result<(), EntityOpError> {
    let ns = scope.namespace_id;
    let space = scope.space_id_bytes;
    let entity = entity.to_bytes();
    let mut forward = wtxn.open_table(SUBJECT_NAMES_TABLE)?;
    let mut reverse = wtxn.open_table(SUBJECT_NAMES_BY_ENTITY_TABLE)?;
    let range = (ns, space, entity, [0; 32])..=(ns, space, entity, [0xFF; 32]);
    for entry in reverse.extract_if(range, |_, _| true)? {
        let (key, _) = entry?;
        let tag = key.value().3;
        if forward.remove((ns, space, tag, entity))?.is_some() {
            track(wtxn, scope, tag, EntityId::from_bytes(entity))?;
        }
    }
    Ok(())
}

fn track(
    txn: &WriteTransaction,
    scope: RowScope,
    name_tag: NameTag,
    entity: EntityId,
) -> Result<(), redb::StorageError> {
    crate::snapshot::GraphVersionEdits::track(
        txn,
        scope,
        crate::VersionRow::SubjectName { name_tag, entity },
    )
    .map_err(crate::snapshot::version_storage_error)
}

pub struct SubjectNames {
    table: redb::ReadOnlyTable<SubjectNameKey, ()>,
}

impl SubjectNames {
    pub fn open(rtxn: &ReadTransaction) -> Result<Self, EntityOpError> {
        Ok(Self {
            table: rtxn.open_table(SUBJECT_NAMES_TABLE)?,
        })
    }

    pub fn entities(
        &self,
        scope: RowScope,
        tag: NameTag,
    ) -> Result<impl Iterator<Item = Result<EntityId, EntityOpError>> + '_, EntityOpError> {
        let ns = scope.namespace_id;
        let space = scope.space_id_bytes;
        let range = (ns, space, tag, [0; 16])..=(ns, space, tag, [0xFF; 16]);
        Ok(self.table.range(range)?.map(|entry| {
            let (key, _) = entry?;
            Ok(EntityId::from_bytes(key.value().3))
        }))
    }
}
