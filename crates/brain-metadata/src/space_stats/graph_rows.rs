use std::collections::BTreeSet;

use brain_core::{MemoryId, RelationId, SpaceId};
use brain_storage::SpaceIdentity;
use redb::{ReadableTable, StorageError, Table, Value, WriteTransaction};

use super::{record_graph_transition, GraphCensus, IndexPrefix, PrefixWriter, SpaceStatsError};
use crate::snapshot::{version_storage_error, GraphVersionEdits};
use crate::tables::relation::{RelationMetadata, CURRENT_RELATIONS_BY_MEMORY};
use crate::tables::space::{space_key, SPACES_TABLE};
use crate::tables::{
    apply_memory_count_delta, entity::EntityMetadata, scope::RowScope,
    statement::StatementMetadata, MemoryCountDelta,
};
use crate::VersionRow;
use crate::{MetadataDbError, PublishedSpaceRecords, SpaceRecordsError};

trait GraphRow: for<'a> Value<SelfType<'a> = Self> + Sized + 'static {
    fn projection(&self) -> (RowScope, GraphCensus);
}

impl GraphRow for EntityMetadata {
    fn projection(&self) -> (RowScope, GraphCensus) {
        (self.scope(), GraphCensus::entity(self))
    }
}

impl GraphRow for RelationMetadata {
    fn projection(&self) -> (RowScope, GraphCensus) {
        (self.scope(), GraphCensus::relation(self))
    }
}

impl GraphRow for StatementMetadata {
    fn projection(&self) -> (RowScope, GraphCensus) {
        (self.scope(), GraphCensus::statement(self))
    }
}

trait RawGraphRow: GraphRow {
    fn track_version(
        txn: &WriteTransaction,
        key: &[u8; 16],
        before: Option<&Self>,
        after: &Self,
    ) -> Result<(), StorageError>;

    fn maintain_memory_relations(
        _txn: &WriteTransaction,
        _key: &[u8; 16],
        _before: Option<&Self>,
        _after: Option<&Self>,
    ) -> Result<(), StorageError> {
        Ok(())
    }
}

impl RawGraphRow for EntityMetadata {
    fn track_version(
        txn: &WriteTransaction,
        _: &[u8; 16],
        before: Option<&Self>,
        after: &Self,
    ) -> Result<(), StorageError> {
        if before == Some(after) {
            return Ok(());
        }
        let scope = after.scope();
        let id = after.entity_id();
        GraphVersionEdits::track(txn, scope, VersionRow::Entity(id))
            .map_err(version_storage_error)?;
        let redirect = |row: &Self| {
            row.merged_into()
                .filter(|_| !row.is_tombstoned() && !row.is_orphaned())
        };
        if before.and_then(redirect) != redirect(after) {
            GraphVersionEdits::track(txn, scope, VersionRow::EntityRedirect(id))
                .map_err(version_storage_error)?;
        }
        Ok(())
    }
}
impl RawGraphRow for RelationMetadata {
    fn track_version(
        txn: &WriteTransaction,
        key: &[u8; 16],
        before: Option<&Self>,
        after: &Self,
    ) -> Result<(), StorageError> {
        if before != Some(after) {
            GraphVersionEdits::track(
                txn,
                after.scope(),
                VersionRow::Relation(RelationId::from_bytes(*key)),
            )
            .map_err(version_storage_error)?;
        }
        Ok(())
    }

    fn maintain_memory_relations(
        txn: &WriteTransaction,
        key: &[u8; 16],
        before: Option<&Self>,
        after: Option<&Self>,
    ) -> Result<(), StorageError> {
        crate::relation::refile_assertion_edges(txn, *key, before, after)?;
        let before = relation_contributions(before);
        let after = relation_contributions(after);
        if before == after {
            return Ok(());
        }
        let Some(identity) = records_identity(txn)? else {
            return Ok(());
        };
        let spaces = txn
            .open_table(SPACES_TABLE)
            .map_err(SpaceStatsError::from)
            .map_err(stats_storage_error)?;
        for contributions in [&before, &after] {
            if let Some(&(namespace, space, _)) = contributions.first() {
                if identity.space() != SpaceId::from(space)
                    || spaces.get(space_key(namespace, space))?.is_none()
                {
                    return Err(StorageError::Io(std::io::Error::other(
                        RelationCountOwnerScopeError,
                    )));
                }
            }
        }
        let mut members = txn
            .open_table(CURRENT_RELATIONS_BY_MEMORY)
            .map_err(SpaceStatsError::from)
            .map_err(stats_storage_error)?;
        for (changes, delta) in [
            (before.difference(&after), -1),
            (after.difference(&before), 1),
        ] {
            for &(namespace, space, evidence) in changes {
                let membership = (namespace, space, evidence, *key);
                let scope = RowScope::from_bytes(namespace, space);
                let memory = MemoryId::from_be_bytes(evidence);
                let insert = delta > 0;
                let present = if insert {
                    members.insert(membership, ())?.is_some()
                } else {
                    members.remove(membership)?.is_some()
                };
                if present == insert {
                    continue;
                }
                PrefixWriter::open(txn)?.change(
                    scope,
                    IndexPrefix::RelationEvidence(Some(memory)),
                    insert,
                )?;
                apply_memory_count_delta(
                    txn,
                    scope,
                    identity,
                    memory,
                    MemoryCountDelta::new(0, 0, delta, 0, 0),
                )
                .map_err(|error| StorageError::Io(std::io::Error::other(error)))?;
            }
        }
        Ok(())
    }
}

fn relation_contributions(row: Option<&RelationMetadata>) -> BTreeSet<(u32, [u8; 16], [u8; 16])> {
    // The evidence index has one key per (scope, memory, relation).
    row.filter(|row| row.is_current() && !row.is_tombstoned())
        .into_iter()
        .flat_map(|row| {
            row.evidence_inline
                .iter()
                .map(|&memory| (row.namespace_id, row.space_id_bytes, memory))
        })
        .collect()
}

#[derive(Debug, thiserror::Error)]
#[error("space records owner and the relation's registered scope disagree")]
struct RelationCountOwnerScopeError;

fn records_identity(txn: &WriteTransaction) -> Result<Option<SpaceIdentity>, StorageError> {
    PublishedSpaceRecords::read_records_owner(txn).map_err(|error| match error {
        SpaceRecordsError::Metadata(MetadataDbError::Storage(error)) => error,
        SpaceRecordsError::Metadata(MetadataDbError::Table(error)) => {
            stats_storage_error(SpaceStatsError::from(error))
        }
        other => StorageError::Io(std::io::Error::other(other)),
    })
}

pub trait GraphRowTable<Row> {
    fn put_graph_row(
        &mut self,
        txn: &WriteTransaction,
        key: &[u8; 16],
        row: &Row,
    ) -> Result<(), StorageError>;

    fn remove_graph_row(
        &mut self,
        txn: &WriteTransaction,
        key: &[u8; 16],
    ) -> Result<(), StorageError>;
}

impl<Row: RawGraphRow> GraphRowTable<Row> for Table<'_, [u8; 16], Row> {
    fn put_graph_row(
        &mut self,
        txn: &WriteTransaction,
        key: &[u8; 16],
        row: &Row,
    ) -> Result<(), StorageError> {
        let before = self.get(key)?.map(|previous| previous.value());
        Row::track_version(txn, key, before.as_ref(), row)?;
        Row::maintain_memory_relations(txn, key, before.as_ref(), Some(row))?;
        self.insert(key, row)?;
        maintain_put(txn, before.as_ref(), row)
    }

    fn remove_graph_row(
        &mut self,
        txn: &WriteTransaction,
        key: &[u8; 16],
    ) -> Result<(), StorageError> {
        let before = self.get(key)?.map(|previous| previous.value());
        Row::maintain_memory_relations(txn, key, before.as_ref(), None)?;
        self.remove(key)?;
        maintain_remove(txn, before.as_ref())
    }
}

fn maintain_put<Row: GraphRow>(
    txn: &WriteTransaction,
    before: Option<&Row>,
    row: &Row,
) -> Result<(), StorageError> {
    let (scope, after) = row.projection();
    let before = match before.map(GraphRow::projection) {
        Some((previous_scope, before)) if previous_scope == scope => before,
        Some((previous_scope, before)) => {
            update(txn, previous_scope, before, GraphCensus::default())?;
            GraphCensus::default()
        }
        None => GraphCensus::default(),
    };
    update(txn, scope, before, after)
}

fn maintain_remove<Row: GraphRow>(
    txn: &WriteTransaction,
    previous: Option<&Row>,
) -> Result<(), StorageError> {
    if let Some(previous) = previous {
        let (scope, before) = previous.projection();
        update(txn, scope, before, GraphCensus::default())?;
    }
    Ok(())
}

fn update(
    txn: &WriteTransaction,
    scope: RowScope,
    before: GraphCensus,
    after: GraphCensus,
) -> Result<(), StorageError> {
    record_graph_transition(txn, scope, before, after).map_err(stats_storage_error)
}

pub fn stats_storage_error(error: SpaceStatsError) -> StorageError {
    match error {
        SpaceStatsError::Storage(error)
        | SpaceStatsError::Table(redb::TableError::Storage(error)) => error,
        error => StorageError::Io(std::io::Error::other(error)),
    }
}

#[path = "graph_versions.rs"]
mod graph_versions;

#[path = "statement_transaction.rs"]
mod statement_transaction;

pub use statement_transaction::{
    materialize_statement_rows, publish_clock_frame, published_head_time, statement_snapshot,
    OpenStatementRows, ResidentStatementChanges, ResidentStatementIndexMaintainer, StatementChange,
    StatementIndexMaintainer, StatementMaintainers, StatementRowWriter, StatementWriteTransaction,
    UndecodableObject,
};

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use brain_core::EntityId;
    use brain_core::{MemoryKind, NamespaceId, SessionId, TrustTier};
    use brain_storage::NamespaceUuid;
    use redb::{Database, ReadableDatabase, TableHandle};
    use std::num::NonZeroUsize;
    use uuid::Uuid;

    use crate::db::SPACE_RECORDS_OWNER_TABLE;

    use crate::tables::{
        fresh_db,
        memory::{memory_scope_index_put, MemoryMetadata, MEMORIES_TABLE},
        read_memory_counts, recount_memory_counts,
        relation::{RELATION_BY_EVIDENCE_TABLE, RELATION_METADATA_TABLE},
        space::SpaceMetadata,
        statement::STATEMENTS_BY_EVIDENCE_TABLE,
        MemoryCountError, MemoryCounts,
    };

    const SCOPE: RowScope = RowScope {
        namespace_id: 7,
        space_id_bytes: [1; 16],
    };
    const RELATION: [u8; 16] = [9; 16];
    const FIRST: MemoryId = MemoryId::from_raw(41);
    const SECOND: MemoryId = MemoryId::from_raw(42);

    fn records(db: &Database) -> SpaceIdentity {
        let namespace = [2; 16];
        let generation = [3; 16];
        let identity = SpaceIdentity::new(
            NamespaceUuid::from_bytes(namespace),
            SCOPE.space(),
            Uuid::from_bytes(generation),
        )
        .unwrap();
        let mut owner = [4; 64];
        owner[..16].copy_from_slice(&namespace);
        owner[16..32].copy_from_slice(&SCOPE.space_id_bytes);
        owner[32..48].copy_from_slice(&generation);
        let txn = db.begin_write().unwrap();
        txn.open_table(SPACE_RECORDS_OWNER_TABLE)
            .unwrap()
            .insert("generation", owner.as_slice())
            .unwrap();
        txn.open_table(SPACES_TABLE)
            .unwrap()
            .insert(
                space_key(SCOPE.namespace_id, SCOPE.space_id_bytes),
                SpaceMetadata::new(1, String::new(), None),
            )
            .unwrap();
        {
            let mut memories = txn.open_table(MEMORIES_TABLE).unwrap();
            for (slot, memory) in [(1, FIRST), (2, SECOND)] {
                let row = MemoryMetadata::new_active(
                    memory,
                    NamespaceId::from(SCOPE.namespace_id),
                    SCOPE.space(),
                    SessionId::NONE,
                    slot,
                    1,
                    None,
                    TrustTier::Observed,
                    MemoryKind::Episodic,
                    [0; 16],
                    0.5,
                    0,
                    1,
                );
                memories.insert(memory.to_be_bytes(), row).unwrap();
            }
        }
        txn.commit().unwrap();
        identity
    }

    fn relation(evidence: &[MemoryId]) -> RelationMetadata {
        let relation = brain_core::Relation::new_root(
            brain_core::RelationId::from(RELATION),
            brain_core::RelationTypeId::from(1),
            EntityId::from_bytes([5; 16]),
            EntityId::from_bytes([6; 16]),
            1.0,
            evidence.to_vec(),
            brain_core::ExtractorId::from(0),
            1,
            false,
        );
        let mut row = crate::tables::relation::metadata_from_relation(
            &relation,
            SCOPE,
            &crate::tables::relation::RelationAttribution::Unattributed,
        )
        .unwrap();
        row.session_id = 0;
        row
    }

    fn put(txn: &WriteTransaction, row: &RelationMetadata) {
        txn.open_table(RELATION_METADATA_TABLE)
            .unwrap()
            .put_graph_row(txn, &RELATION, row)
            .unwrap();
        let mut evidence = txn.open_table(RELATION_BY_EVIDENCE_TABLE).unwrap();
        for memory in [FIRST, SECOND] {
            let bytes = memory.to_be_bytes();
            let key = (SCOPE.namespace_id, SCOPE.space_id_bytes, bytes, RELATION);
            if row.evidence_inline.contains(&bytes) {
                evidence.insert(key, ()).unwrap();
            } else {
                evidence.remove(key).unwrap();
            }
        }
    }

    fn commit(db: &Database, row: &RelationMetadata) {
        let txn = db.begin_write().unwrap();
        put(&txn, row);
        txn.commit().unwrap();
    }

    fn remove_relation(txn: &WriteTransaction) {
        txn.open_table(RELATION_METADATA_TABLE)
            .unwrap()
            .remove_graph_row(txn, &RELATION)
            .unwrap();
        let mut evidence = txn.open_table(RELATION_BY_EVIDENCE_TABLE).unwrap();
        for memory in [FIRST, SECOND] {
            evidence
                .remove((
                    SCOPE.namespace_id,
                    SCOPE.space_id_bytes,
                    memory.to_be_bytes(),
                    RELATION,
                ))
                .unwrap();
        }
    }

    fn assert_counts(db: &Database, identity: SpaceIdentity, expected: [u64; 2]) {
        let txn = db.begin_read().unwrap();
        for (memory, expected) in [FIRST, SECOND].into_iter().zip(expected) {
            let actual = read_memory_counts(&txn, SCOPE, identity, identity, memory).unwrap();
            assert_eq!(actual, recount_memory_counts(&txn, SCOPE, memory).unwrap());
            assert_eq!(actual.relations(), expected);
        }
    }

    fn seed_rebuild_index(txn: &WriteTransaction, size: u64) {
        let mut memories = txn.open_table(MEMORIES_TABLE).unwrap();
        for index in 0..size {
            let memory = MemoryId::from_raw(41 + u128::from(index));
            if index >= 2 {
                let row = MemoryMetadata::new_active(
                    memory,
                    NamespaceId::from(SCOPE.namespace_id),
                    SCOPE.space(),
                    SessionId::NONE,
                    index + 1,
                    1,
                    None,
                    TrustTier::Observed,
                    MemoryKind::Episodic,
                    [0; 16],
                    0.5,
                    0,
                    1,
                );
                memories.insert(memory.to_be_bytes(), row).unwrap();
            }
            memory_scope_index_put(
                txn,
                SCOPE.namespace_id,
                SCOPE.space_id_bytes,
                memory.to_be_bytes(),
            )
            .unwrap();
        }
    }

    #[test]
    fn memories_rebuild_graph_counts_from_pinned_records() {
        for size in [10_u64, 15] {
            let dir = tempfile::tempdir().unwrap();
            let db = fresh_db(&dir);
            let identity = records(&db);
            let live = || {
                let read = db.begin_read().unwrap();
                [FIRST, SECOND].map(|memory| {
                    read_memory_counts(&read, SCOPE, identity, identity, memory)
                        .unwrap()
                        .relations()
                })
            };

            let txn = db.begin_write().unwrap();
            seed_rebuild_index(&txn, size);
            put(&txn, &relation(&[FIRST, SECOND]));
            apply_memory_count_delta(
                &txn,
                SCOPE,
                identity,
                FIRST,
                MemoryCountDelta::new(0, 0, 9, 0, 0),
            )
            .unwrap();
            apply_memory_count_delta(
                &txn,
                SCOPE,
                identity,
                SECOND,
                MemoryCountDelta::new(0, 0, 7, 0, 0),
            )
            .unwrap();
            txn.commit().unwrap();
            assert_eq!(live(), [10, 8]);

            let source = db.begin_read().unwrap();
            let step = |txn: &WriteTransaction, after| {
                MemoryCounts::rebuild_step(&source, txn, SCOPE, identity, after, NonZeroUsize::MIN)
            };
            let txn = db.begin_write().unwrap();
            let foreign = SpaceIdentity::new(
                NamespaceUuid::from_bytes([2; 16]),
                SCOPE.space(),
                Uuid::from_bytes([5; 16]),
            )
            .unwrap();
            let table_names = || {
                txn.list_tables()
                    .unwrap()
                    .map(|table| table.name().to_owned())
                    .collect::<std::collections::BTreeSet<_>>()
            };
            let tables_before = table_names();
            assert!(matches!(
                MemoryCounts::rebuild_step(&source, &txn, SCOPE, foreign, None, NonZeroUsize::MIN,),
                Err(MemoryCountError::ForeignGeneration)
            ));
            assert!(matches!(
                MemoryCounts::publish_rebuilt(&txn, SCOPE, foreign, None),
                Err(MemoryCountError::ForeignGeneration)
            ));
            assert_eq!(table_names(), tables_before);
            txn.commit().unwrap();
            assert_eq!(live(), [10, 8]);

            let txn = db.begin_write().unwrap();
            assert!(matches!(
                MemoryCounts::publish_rebuilt(&txn, SCOPE, identity, None),
                Err(MemoryCountError::MissingRebuildBank)
            ));
            assert_eq!(step(&txn, None).unwrap(), (Some(FIRST), false));
            txn.commit().unwrap();

            let txn = db.begin_write().unwrap();
            assert!(matches!(
                MemoryCounts::publish_rebuilt(&txn, SCOPE, identity, Some(FIRST)),
                Err(MemoryCountError::StaleRebuildCursor)
            ));
            assert!(matches!(
                step(&txn, Some(SECOND)),
                Err(MemoryCountError::StaleRebuildCursor)
            ));
            assert_eq!(step(&txn, Some(FIRST)).unwrap(), (Some(SECOND), false));
            txn.abort().unwrap();
            assert_eq!(live(), [10, 8]);

            let mut cursor = Some(FIRST);
            for index in 1..size {
                let txn = db.begin_write().unwrap();
                let (last, complete) = step(&txn, cursor).unwrap();
                assert_eq!(last, Some(MemoryId::from_raw(41 + u128::from(index))));
                assert_eq!(complete, index + 1 == size);
                cursor = last;
                txn.commit().unwrap();
            }
            assert_eq!(live(), [10, 8]);
            let txn = db.begin_write().unwrap();
            assert!(matches!(
                MemoryCounts::publish_rebuilt(&txn, SCOPE, identity, Some(FIRST)),
                Err(MemoryCountError::StaleRebuildCursor)
            ));
            MemoryCounts::publish_rebuilt(&txn, SCOPE, identity, cursor).unwrap();
            txn.commit().unwrap();
            assert_counts(&db, identity, [1, 1]);
            assert_eq!(
                read_memory_counts(&source, SCOPE, identity, identity, FIRST)
                    .unwrap()
                    .relations(),
                10
            );

            let key = (
                SCOPE.namespace_id,
                SCOPE.space_id_bytes,
                SECOND.to_be_bytes(),
                [8; 16],
            );
            for kind in ["statement", "relation"] {
                let txn = db.begin_write().unwrap();
                if kind == "statement" {
                    txn.open_table(STATEMENTS_BY_EVIDENCE_TABLE)
                        .unwrap()
                        .insert(key, ())
                        .unwrap();
                } else {
                    txn.open_table(STATEMENTS_BY_EVIDENCE_TABLE)
                        .unwrap()
                        .remove(key)
                        .unwrap();
                    txn.open_table(RELATION_BY_EVIDENCE_TABLE)
                        .unwrap()
                        .insert(key, ())
                        .unwrap();
                }
                txn.commit().unwrap();
                let broken = db.begin_read().unwrap();
                let txn = db.begin_write().unwrap();
                let (last, complete) = MemoryCounts::rebuild_step(
                    &broken,
                    &txn,
                    SCOPE,
                    identity,
                    None,
                    NonZeroUsize::MIN,
                )
                .unwrap();
                assert_eq!((last, complete), (Some(FIRST), false));
                txn.commit().unwrap();

                let txn = db.begin_write().unwrap();
                assert!(matches!(
                    MemoryCounts::rebuild_step(
                        &broken, &txn, SCOPE, identity, last, NonZeroUsize::MIN,
                    ),
                    Err(MemoryCountError::DanglingEvidence { memory: SECOND, kind: actual, .. })
                        if actual == kind
                ));
                txn.abort().unwrap();

                let txn = db.begin_write().unwrap();
                assert!(matches!(
                    MemoryCounts::publish_rebuilt(&txn, SCOPE, identity, last),
                    Err(MemoryCountError::StaleRebuildCursor)
                ));
                txn.abort().unwrap();
                assert_eq!(live(), [1, 1]);
            }

            let txn = db.begin_write().unwrap();
            txn.open_table(RELATION_BY_EVIDENCE_TABLE)
                .unwrap()
                .remove(key)
                .unwrap();
            txn.commit().unwrap();

            let abandoned = db.begin_read().unwrap();
            let txn = db.begin_write().unwrap();
            assert_eq!(
                MemoryCounts::rebuild_step(
                    &abandoned,
                    &txn,
                    SCOPE,
                    identity,
                    None,
                    NonZeroUsize::MIN,
                )
                .unwrap(),
                (Some(FIRST), false)
            );
            txn.commit().unwrap();

            let txn = db.begin_write().unwrap();
            remove_relation(&txn);
            txn.commit().unwrap();
            let fresh = db.begin_read().unwrap();
            let txn = db.begin_write().unwrap();
            let (last, complete) = MemoryCounts::rebuild_step(
                &fresh,
                &txn,
                SCOPE,
                identity,
                None,
                NonZeroUsize::new(25).unwrap(),
            )
            .unwrap();
            assert_eq!(last, cursor);
            assert!(complete);
            txn.commit().unwrap();

            let txn = db.begin_write().unwrap();
            MemoryCounts::publish_rebuilt(&txn, SCOPE, identity, last).unwrap();
            txn.commit().unwrap();
            assert_counts(&db, identity, [0, 0]);
        }
    }

    #[test]
    fn memories_records_revision_rebuild() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        let identity = records(&db);
        let txn = db.begin_write().unwrap();
        seed_rebuild_index(&txn, 10);
        put(&txn, &relation(&[FIRST, SECOND]));
        txn.commit().unwrap();

        let source = db.begin_read().unwrap();
        let rebuild = || {
            let txn = db.begin_write().unwrap();
            let (cursor, complete) = MemoryCounts::rebuild_step(
                &source,
                &txn,
                SCOPE,
                identity,
                None,
                NonZeroUsize::new(10).unwrap(),
            )
            .unwrap();
            assert!(complete);
            txn.commit().unwrap();
            cursor
        };

        let cursor = rebuild();
        let txn = db.begin_write().unwrap();
        MemoryCounts::publish_rebuilt(&txn, SCOPE, identity, cursor).unwrap();
        txn.commit().unwrap();
        assert_counts(&db, identity, [1, 1]);

        let cursor = rebuild();
        let txn = db.begin_write().unwrap();
        remove_relation(&txn);
        txn.commit().unwrap();
        assert_counts(&db, identity, [0, 0]);

        let txn = db.begin_write().unwrap();
        assert!(matches!(
            MemoryCounts::publish_rebuilt(&txn, SCOPE, identity, cursor),
            Err(MemoryCountError::RevisionMoved)
        ));
        txn.commit().unwrap();
        assert_counts(&db, identity, [0, 0]);
    }

    #[test]
    fn memories_count_graph_relation_insert_supersede_tombstone() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        let identity = records(&db);
        let mut row = relation(&[FIRST, FIRST, SECOND]);
        commit(&db, &row);
        assert_counts(&db, identity, [1, 1]);
        row.evidence_inline.retain(|id| *id == FIRST.to_be_bytes());
        commit(&db, &row);
        assert_counts(&db, identity, [1, 0]);
        row.is_current = 0;
        commit(&db, &row);
        assert_counts(&db, identity, [0, 0]);
        row.is_current = 1;
        commit(&db, &row);
        assert_counts(&db, identity, [1, 0]);
        row.tombstoned = 1;
        commit(&db, &row);
        assert_counts(&db, identity, [0, 0]);
    }

    #[test]
    fn memories_count_graph_abort_keeps_counts() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        let identity = records(&db);
        commit(&db, &relation(&[FIRST]));
        let txn = db.begin_write().unwrap();
        put(&txn, &relation(&[SECOND]));
        txn.abort().unwrap();
        assert_counts(&db, identity, [1, 0]);
        let txn = db.begin_read().unwrap();
        let relations = txn.open_table(RELATION_METADATA_TABLE).unwrap();
        assert_eq!(
            relations
                .get(RELATION)
                .unwrap()
                .unwrap()
                .value()
                .evidence_inline,
            [FIRST.to_be_bytes()]
        );
    }

    #[test]
    fn memories_count_graph_relation_remove() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        let identity = records(&db);
        commit(&db, &relation(&[FIRST, SECOND]));
        assert_counts(&db, identity, [1, 1]);
        let txn = db.begin_write().unwrap();
        remove_relation(&txn);
        txn.commit().unwrap();
        assert_counts(&db, identity, [0, 0]);
    }

    #[test]
    fn memories_count_graph_shared_store_has_no_records_counts() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        commit(&db, &relation(&[FIRST]));
        let txn = db.begin_read().unwrap();
        assert!(txn
            .open_table(RELATION_METADATA_TABLE)
            .unwrap()
            .get(RELATION)
            .unwrap()
            .is_some());
        assert!(matches!(
            txn.open_table(SPACE_RECORDS_OWNER_TABLE),
            Err(redb::TableError::TableDoesNotExist(_))
        ));
    }

    #[test]
    fn memories_count_graph_invalid_owner_refuses_write() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        let identity = records(&db);

        for owner in [Some([8_u8; 64]), None] {
            let txn = db.begin_write().unwrap();
            {
                let mut owners = txn.open_table(SPACE_RECORDS_OWNER_TABLE).unwrap();
                if let Some(owner) = owner {
                    owners.insert("generation", owner.as_slice()).unwrap();
                } else {
                    owners.remove("generation").unwrap();
                }
            }
            let error = txn
                .open_table(RELATION_METADATA_TABLE)
                .unwrap()
                .put_graph_row(&txn, &RELATION, &relation(&[FIRST]))
                .unwrap_err();
            let StorageError::Io(error) = error else {
                panic!("{error}")
            };
            let cause = error.get_ref().unwrap();
            if owner.is_some() {
                assert!(cause.is::<RelationCountOwnerScopeError>());
            } else {
                assert!(matches!(
                    cause.downcast_ref::<SpaceRecordsError>(),
                    Some(SpaceRecordsError::MissingOwnerRecord)
                ));
            }
            txn.abort().unwrap();
            assert_counts(&db, identity, [0, 0]);
        }
    }
}
