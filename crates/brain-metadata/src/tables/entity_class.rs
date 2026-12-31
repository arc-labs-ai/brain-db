//! Entity class membership — which generic classes an entity is, per space.
//!
//! A class is the plain common noun for what a referent is ("tournament",
//! "dog", "manuscript"), interned as an open entity type in the space's
//! registry ([`crate::tables::entity_type::intern_open_class_type`]). An
//! entity keeps its one coarse kind and its identity; a class is an extra,
//! multi-valued tag beside it and never takes part in identity agreement.
//!
//! Two tables hold the same set of `(entity, class)` pairs in both orders:
//!
//! - [`ENTITIES_BY_CLASS_TABLE`] answers "which entities in this space are
//!   tournaments" as one contiguous range;
//! - [`CLASSES_BY_ENTITY_TABLE`] answers "what classes is this entity" as one
//!   contiguous range, which a merge unions and a forget clears.
//!
//! Every key leads with `(namespace_id, space)`, so a range never crosses a
//! space and there is no namespace-wide read. A pair is present in both tables
//! or in neither: [`ClassTagWriter`] is the only writer and changes both in the
//! caller's write transaction, together with the class sets of every holder
//! with a claim about the entity ([`crate::tables::set_members`]).
//!
//! Each key is 40 bytes, fixed width (4 namespace + 16 space + 4 class +
//! 16 entity, or the same fields with entity before class), and the value is
//! empty. One pair therefore costs 80 key bytes across the two tables before
//! B-tree page overhead.

use brain_core::{EntityId, EntityTypeId};
use redb::{ReadableTable, StorageError, Table, TableDefinition, TableError, WriteTransaction};
#[cfg(target_os = "linux")]
use {brain_core::MemoryId, redb::TableHandle, std::collections::BTreeSet};

use crate::tables::scope::RowScope;

/// `(namespace_id, space, class type id, entity)`.
pub type EntitiesByClassKey = (u32, [u8; 16], u32, [u8; 16]);

/// `(namespace_id, space, entity, class type id)`.
pub type ClassesByEntityKey = (u32, [u8; 16], [u8; 16], u32);

/// The entities of one class in one space, ordered by entity id.
pub const ENTITIES_BY_CLASS_TABLE: TableDefinition<'static, EntitiesByClassKey, ()> =
    TableDefinition::new("entities_by_class");

/// The classes of one entity in one space, ordered by class type id.
pub const CLASSES_BY_ENTITY_TABLE: TableDefinition<'static, ClassesByEntityKey, ()> =
    TableDefinition::new("classes_by_entity");

/// The inclusive range of [`ENTITIES_BY_CLASS_TABLE`] rows naming the entities
/// of `class` in `scope`.
#[must_use]
pub fn class_members_bounds(
    scope: RowScope,
    class: EntityTypeId,
) -> (EntitiesByClassKey, EntitiesByClassKey) {
    (
        (
            scope.namespace_id,
            scope.space_id_bytes,
            class.raw(),
            [0u8; 16],
        ),
        (
            scope.namespace_id,
            scope.space_id_bytes,
            class.raw(),
            [0xffu8; 16],
        ),
    )
}

/// The inclusive range of [`CLASSES_BY_ENTITY_TABLE`] rows naming the classes
/// of `entity` in `scope`.
#[must_use]
pub fn entity_classes_bounds(
    scope: RowScope,
    entity: EntityId,
) -> (ClassesByEntityKey, ClassesByEntityKey) {
    let entity = entity.to_bytes();
    (
        (scope.namespace_id, scope.space_id_bytes, entity, 0),
        (scope.namespace_id, scope.space_id_bytes, entity, u32::MAX),
    )
}

// The pending source touches exist inside an enrolled records transaction.
// Class pairs cancel on a reversal, and memory IDs are recorded once.
#[cfg(target_os = "linux")]
type GenerationTermSourceKey = (u32, [u8; 16], [u8; 16], Option<u32>);

#[cfg(target_os = "linux")]
const GENERATION_TERM_SOURCES: TableDefinition<GenerationTermSourceKey, ()> =
    TableDefinition::new("__pending_generation_term_sources");

// A term source changed in a records transaction that is not enrolled in a
// term advance; the commit cannot keep the term rows covering.
#[cfg(target_os = "linux")]
const UNTRACKED_GENERATION_TERM_SOURCES: TableDefinition<(), ()> =
    TableDefinition::new("__untracked_generation_term_sources");

#[cfg(target_os = "linux")]
pub struct GenerationTermSources<'txn>(Table<'txn, GenerationTermSourceKey, ()>);

#[cfg(target_os = "linux")]
type GenerationTermSourceTouches = (BTreeSet<MemoryId>, BTreeSet<EntityId>);

#[cfg(target_os = "linux")]
impl<'txn> GenerationTermSources<'txn> {
    pub fn pending(txn: &'txn WriteTransaction) -> Result<Self, TableError> {
        txn.open_table(GENERATION_TERM_SOURCES).map(Self)
    }

    pub fn finish(txn: &WriteTransaction) -> Result<(), TableError> {
        txn.delete_table(GENERATION_TERM_SOURCES).map(|_| ())
    }

    pub fn open(txn: &'txn WriteTransaction) -> Result<Option<Self>, TableError> {
        if txn
            .list_tables()?
            .any(|table| table.name() == GENERATION_TERM_SOURCES.name())
        {
            return Self::pending(txn).map(Some);
        }
        Ok(None)
    }

    pub fn touch_memory(
        txn: &'txn WriteTransaction,
        scope: RowScope,
        memory: MemoryId,
    ) -> Result<(), TableError> {
        match Self::open(txn)? {
            Some(mut sources) => {
                sources.0.insert(
                    (
                        scope.namespace_id,
                        scope.space_id_bytes,
                        memory.to_be_bytes(),
                        None,
                    ),
                    (),
                )?;
            }
            None => Self::record_untracked(txn)?,
        }
        Ok(())
    }

    /// Record that `txn` changed a term source without a term advance.
    pub fn record_untracked(txn: &WriteTransaction) -> Result<(), StorageError> {
        let mut untracked = txn
            .open_table(UNTRACKED_GENERATION_TERM_SOURCES)
            .map_err(|error| match error {
                TableError::Storage(error) => error,
                other => StorageError::Io(std::io::Error::other(other)),
            })?;
        untracked.insert((), ())?;
        Ok(())
    }

    /// Whether `txn` changed no term source: it is not enrolled in a term
    /// advance and recorded no untracked change. Clears the untracked record.
    pub fn settle_unchanged(txn: &WriteTransaction) -> Result<bool, TableError> {
        let mut enrolled = false;
        let mut untracked = false;
        for table in txn.list_tables()? {
            enrolled |= table.name() == GENERATION_TERM_SOURCES.name();
            untracked |= table.name() == UNTRACKED_GENERATION_TERM_SOURCES.name();
        }
        if untracked {
            txn.delete_table(UNTRACKED_GENERATION_TERM_SOURCES)?;
        }
        Ok(!enrolled && !untracked)
    }

    fn toggle_class(
        &mut self,
        (ns, space, entity, class): ClassesByEntityKey,
    ) -> Result<(), StorageError> {
        let key = (ns, space, entity, Some(class));
        if self.0.remove(key)?.is_none() {
            self.0.insert(key, ())?;
        }
        Ok(())
    }

    pub fn in_scope(&self, scope: RowScope) -> Result<GenerationTermSourceTouches, StorageError> {
        let mut memories = BTreeSet::new();
        let mut entities = BTreeSet::new();
        let key = |id, class| (scope.namespace_id, scope.space_id_bytes, id, class);
        for entry in self
            .0
            .range(key([0; 16], None)..=key([u8::MAX; 16], Some(u32::MAX)))?
        {
            let (_, _, id, class) = entry?.0.value();
            match class {
                Some(_) => {
                    entities.insert(EntityId::from_bytes(id));
                }
                None => {
                    memories.insert(MemoryId::from_be_bytes(id));
                }
            }
        }
        Ok((memories, entities))
    }
}

/// The writer of class tags: records and removes `(entity, class)` pairs in
/// both class indexes, and refiles the claims about the entity into or out of
/// their holders' class sets in the same write transaction.
pub struct ClassTagWriter<'txn> {
    txn: &'txn WriteTransaction,
    by_class: Table<'txn, EntitiesByClassKey, ()>,
    by_entity: Table<'txn, ClassesByEntityKey, ()>,
    #[cfg(target_os = "linux")]
    term_sources: Option<GenerationTermSources<'txn>>,
}

impl<'txn> ClassTagWriter<'txn> {
    /// Open both class indexes in `txn`.
    pub fn open(txn: &'txn WriteTransaction) -> Result<Self, TableError> {
        Ok(Self {
            txn,
            by_class: txn.open_table(ENTITIES_BY_CLASS_TABLE)?,
            by_entity: txn.open_table(CLASSES_BY_ENTITY_TABLE)?,
            #[cfg(target_os = "linux")]
            term_sources: GenerationTermSources::open(txn)?,
        })
    }

    /// Record that `entity` is a `class` in `scope`. A class with no stored
    /// vector and no queued row is queued for its embedding in the same
    /// transaction.
    ///
    /// Idempotent: returns `false` when the pair was already recorded.
    pub fn tag(
        &mut self,
        scope: RowScope,
        entity: EntityId,
        class: EntityTypeId,
    ) -> Result<bool, StorageError> {
        let (ns, space, entity_bytes, class_raw) = (
            scope.namespace_id,
            scope.space_id_bytes,
            entity.to_bytes(),
            class.raw(),
        );
        let fresh = self
            .by_entity
            .insert(&(ns, space, entity_bytes, class_raw), &())?
            .is_none();
        self.by_class
            .insert(&(ns, space, class_raw, entity_bytes), &())?;
        if fresh {
            crate::set_members::refile_class(self.txn, scope, entity, class, true)?;
            crate::space_class_vectors::class_embed_enqueue_type(self.txn, scope, class)?;
            #[cfg(target_os = "linux")]
            match &mut self.term_sources {
                Some(sources) => sources.toggle_class((ns, space, entity_bytes, class_raw))?,
                None => GenerationTermSources::record_untracked(self.txn)?,
            }
        }
        Ok(fresh)
    }

    /// Remove the record that `entity` is a `class` in `scope`.
    ///
    /// Returns `false` when the pair was not recorded.
    pub fn untag(
        &mut self,
        scope: RowScope,
        entity: EntityId,
        class: EntityTypeId,
    ) -> Result<bool, StorageError> {
        let (ns, space, entity_bytes, class_raw) = (
            scope.namespace_id,
            scope.space_id_bytes,
            entity.to_bytes(),
            class.raw(),
        );
        let present = self
            .by_entity
            .remove(&(ns, space, entity_bytes, class_raw))?
            .is_some();
        self.by_class
            .remove(&(ns, space, class_raw, entity_bytes))?;
        if present {
            crate::set_members::refile_class(self.txn, scope, entity, class, false)?;
            #[cfg(target_os = "linux")]
            match &mut self.term_sources {
                Some(sources) => sources.toggle_class((ns, space, entity_bytes, class_raw))?,
                None => GenerationTermSources::record_untracked(self.txn)?,
            }
        }
        Ok(present)
    }

    /// The classes of `entity` in `scope`, ascending by class type id, at
    /// most `limit` of them.
    pub fn classes_of(
        &self,
        scope: RowScope,
        entity: EntityId,
        limit: usize,
    ) -> Result<Vec<EntityTypeId>, StorageError> {
        classes_of_entity(&self.by_entity, scope, entity, limit)
    }
}

/// The classes of `entity` in `scope`, ascending by class type id, at most
/// `limit` of them.
pub fn classes_of_entity(
    by_entity: &impl ReadableTable<ClassesByEntityKey, ()>,
    scope: RowScope,
    entity: EntityId,
    limit: usize,
) -> Result<Vec<EntityTypeId>, redb::StorageError> {
    let (lo, hi) = entity_classes_bounds(scope, entity);
    let mut classes = Vec::new();
    for row in by_entity.range(lo..=hi)?.take(limit) {
        classes.push(EntityTypeId::from(row?.0.value().3));
    }
    Ok(classes)
}

/// The entities of `class` in `scope` after `after` (exclusive, `None` from
/// the start), ascending by entity id, at most `limit` of them.
pub fn entities_of_class(
    by_class: &impl ReadableTable<EntitiesByClassKey, ()>,
    scope: RowScope,
    class: EntityTypeId,
    after: Option<EntityId>,
    limit: usize,
) -> Result<Vec<EntityId>, redb::StorageError> {
    let (lo, hi) = class_members_bounds(scope, class);
    let start = after.map_or(lo, |after| {
        (
            scope.namespace_id,
            scope.space_id_bytes,
            class.raw(),
            after.to_bytes(),
        )
    });
    let mut entities = Vec::new();
    for row in by_class.range(start..=hi)? {
        let entity = row?.0.value().3;
        if after.is_some_and(|after| after.to_bytes() == entity) {
            continue;
        }
        if entities.len() == limit {
            break;
        }
        entities.push(EntityId::from_bytes(entity));
    }
    Ok(entities)
}

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use crate::tables::fresh_db;
    use redb::{ReadableDatabase, ReadableTableMetadata, Value};

    const NS: u32 = 7;
    const SPACE: [u8; 16] = [0xA1; 16];

    fn scope() -> RowScope {
        RowScope::from_bytes(NS, SPACE)
    }

    fn entity(byte: u8) -> EntityId {
        EntityId::from_bytes([byte; 16])
    }

    fn tag(db: &redb::Database, scope: RowScope, entity: EntityId, class: u32) -> bool {
        let wtxn = db.begin_write().unwrap();
        let fresh = ClassTagWriter::open(&wtxn)
            .unwrap()
            .tag(scope, entity, EntityTypeId::from(class))
            .unwrap();
        wtxn.commit().unwrap();
        fresh
    }

    /// A membership key is 40 fixed bytes in either order, so a pair costs
    /// 80 key bytes across both indexes.
    #[test]
    fn membership_keys_are_forty_fixed_bytes() {
        assert_eq!(EntitiesByClassKey::fixed_width(), Some(40));
        assert_eq!(ClassesByEntityKey::fixed_width(), Some(40));
        assert_eq!(<() as Value>::fixed_width(), Some(0));
    }

    /// A class's members are one range inside its own space: another class,
    /// another space and another namespace sort outside it.
    #[test]
    fn class_range_stays_inside_its_class_and_space() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        tag(&db, scope(), entity(1), 5);
        tag(&db, scope(), entity(2), 5);
        tag(&db, scope(), entity(3), 6);
        tag(&db, scope(), entity(4), 4);
        tag(&db, RowScope::from_bytes(NS, [0xA2; 16]), entity(5), 5);
        tag(&db, RowScope::from_bytes(NS + 1, SPACE), entity(6), 5);
        tag(&db, RowScope::from_bytes(NS - 1, SPACE), entity(7), 5);

        let rtxn = db.begin_read().unwrap();
        let by_class = rtxn.open_table(ENTITIES_BY_CLASS_TABLE).unwrap();
        let members =
            entities_of_class(&by_class, scope(), EntityTypeId::from(5), None, 10).unwrap();
        assert_eq!(members, vec![entity(1), entity(2)]);
    }

    /// An entity's classes are one range inside its own space, ascending by
    /// class id, and the class ids at the u32 extremes are inside it.
    #[test]
    fn entity_range_holds_every_class_of_that_entity_only() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        tag(&db, scope(), entity(1), u32::MAX);
        tag(&db, scope(), entity(1), 0);
        tag(&db, scope(), entity(1), 9);
        tag(&db, scope(), entity(2), 3);
        tag(&db, RowScope::from_bytes(NS, [0xA2; 16]), entity(1), 4);

        let rtxn = db.begin_read().unwrap();
        let by_entity = rtxn.open_table(CLASSES_BY_ENTITY_TABLE).unwrap();
        let classes = classes_of_entity(&by_entity, scope(), entity(1), 10).unwrap();
        assert_eq!(
            classes,
            vec![
                EntityTypeId::from(0),
                EntityTypeId::from(9),
                EntityTypeId::from(u32::MAX)
            ]
        );
        assert_eq!(
            classes_of_entity(&by_entity, scope(), entity(1), 2)
                .unwrap()
                .len(),
            2
        );
    }

    /// Tagging twice records one pair; untagging removes it from both
    /// indexes, and an absent pair reports false.
    #[test]
    fn tag_and_untag_keep_both_indexes_in_step() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        assert!(tag(&db, scope(), entity(1), 5));
        assert!(!tag(&db, scope(), entity(1), 5));

        let wtxn = db.begin_write().unwrap();
        {
            let mut tags = ClassTagWriter::open(&wtxn).unwrap();
            assert_eq!(tags.by_class.len().unwrap(), 1);
            assert_eq!(tags.by_entity.len().unwrap(), 1);
            let class = EntityTypeId::from(5);
            assert!(tags.untag(scope(), entity(1), class).unwrap());
            assert!(!tags.untag(scope(), entity(1), class).unwrap());
            assert_eq!(tags.by_class.len().unwrap(), 0);
            assert_eq!(tags.by_entity.len().unwrap(), 0);
        }
        wtxn.commit().unwrap();
    }

    /// Paging a class resumes strictly after the last entity returned.
    #[test]
    fn class_pages_resume_after_the_last_member() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        for byte in 1..=5 {
            tag(&db, scope(), entity(byte), 5);
        }
        let rtxn = db.begin_read().unwrap();
        let by_class = rtxn.open_table(ENTITIES_BY_CLASS_TABLE).unwrap();
        let class = EntityTypeId::from(5);
        let first = entities_of_class(&by_class, scope(), class, None, 2).unwrap();
        assert_eq!(first, vec![entity(1), entity(2)]);
        let next = entities_of_class(&by_class, scope(), class, first.last().copied(), 2).unwrap();
        assert_eq!(next, vec![entity(3), entity(4)]);
        let last = entities_of_class(&by_class, scope(), class, next.last().copied(), 2).unwrap();
        assert_eq!(last, vec![entity(5)]);
    }
}
