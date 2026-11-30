//! A space store's rows as raw bytes: every table, every row, exactly as redb
//! stores them — the lossless form an Offloaded space's archive carries
//! (§8c, §11a).
//!
//! redb reads a table only through its Rust key and value types, so the
//! tables are listed here by definition. That list is checked against the
//! store at dump time: a store holding a table this module does not know is
//! refused rather than archived without it, because an archive missing a
//! table is data loss. Payload columns are dumped as stored — ciphertext
//! under the subject's data key — and are never opened here.

use redb::{
    Key, MultimapTableHandle, ReadTransaction, ReadableDatabase, ReadableTable, TableDefinition,
    TableError, TableHandle, Value, WriteTransaction,
};

#[allow(clippy::wildcard_imports)]
use super::all_table_imports::*;
use super::memory_artifacts::MEMORY_ARTIFACTS_TABLE;
use crate::storage_version::SCHEMA_META_TABLE;

/// One row of one table, as redb stores it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RawRow {
    pub table: String,
    pub key: Vec<u8>,
    pub value: Vec<u8>,
}

/// Why a store's rows could not be dumped or loaded.
#[derive(Debug, thiserror::Error)]
pub enum RawRowsError {
    #[error("table {0:?} is not one a space store holds; refusing rather than dropping it")]
    UnknownTable(String),
    #[error("multimap table {0:?}: a space store holds none")]
    Multimap(String),
    #[error("redb table: {0}")]
    Table(#[from] TableError),
    #[error("redb storage: {0}")]
    Storage(#[from] redb::StorageError),
    #[error("redb transaction: {0}")]
    Transaction(#[from] redb::TransactionError),
    #[error("redb commit: {0}")]
    Commit(#[from] redb::CommitError),
    #[error("redb database: {0}")]
    Database(#[from] redb::DatabaseError),
}

fn dump_table<K: Key + 'static, V: Value + 'static>(
    rtxn: &ReadTransaction,
    def: TableDefinition<'static, K, V>,
    out: &mut Vec<RawRow>,
) -> Result<(), RawRowsError> {
    let table = match rtxn.open_table(def) {
        Ok(table) => table,
        Err(TableError::TableDoesNotExist(_)) => return Ok(()),
        Err(e) => return Err(e.into()),
    };
    for entry in table.iter()? {
        let (k, v) = entry?;
        out.push(RawRow {
            table: def.name().to_owned(),
            key: K::as_bytes(&k.value()).as_ref().to_vec(),
            value: V::as_bytes(&v.value()).as_ref().to_vec(),
        });
    }
    Ok(())
}

fn load_table<K: Key + 'static, V: Value + 'static>(
    wtxn: &WriteTransaction,
    def: TableDefinition<'static, K, V>,
    rows: &[&RawRow],
) -> Result<(), RawRowsError> {
    let mut table = wtxn.open_table(def)?;
    for row in rows {
        table.insert(K::from_bytes(&row.key), V::from_bytes(&row.value))?;
    }
    Ok(())
}

macro_rules! space_store_tables {
    ($($table:ident),* $(,)?) => {
        /// The name of every table a space store may hold.
        #[must_use]
        pub fn known_tables() -> Vec<&'static str> {
            vec![$($table.name()),*]
        }

        fn dump_known(rtxn: &ReadTransaction, out: &mut Vec<RawRow>) -> Result<(), RawRowsError> {
            $(dump_table(rtxn, $table, out)?;)*
            Ok(())
        }

        fn load_known(
            wtxn: &WriteTransaction,
            name: &str,
            rows: &[&RawRow],
        ) -> Result<(), RawRowsError> {
            $(if name == $table.name() {
                return load_table(wtxn, $table, rows);
            })*
            Err(RawRowsError::UnknownTable(name.to_owned()))
        }
    };
}

space_store_tables!(
    SCHEMA_META_TABLE,
    IDEMPOTENCY_TABLE,
    NEXT_LSN_TABLE,
    MEMORY_ARTIFACTS_TABLE,
    MEMORY_VECTORS_TABLE,
    ARENA_SLOT_CURSOR_TABLE,
    ARENA_SLOT_CURSOR_WITNESS_TABLE,
    EXTRACTOR_AUDIT_TABLE,
    EXTRACTOR_AUDIT_BY_MEMORY_TABLE,
    EXTRACTOR_AUDIT_BY_EXTRACTOR_TABLE,
    EXTRACTOR_AUDIT_BY_TIME_TABLE,
    ENTITY_RESOLUTION_AUDIT_TABLE,
    STATEMENT_CONTRADICTION_AUDIT_TABLE,
    SESSIONS_TABLE,
    SESSION_BY_SCOPE_TABLE,
    EDGES_TABLE,
    EDGES_REVERSE_TABLE,
    ENTITIES_TABLE,
    ENTITY_BY_NAME_TAG_TABLE,
    ENTITY_ALIAS_TAGS_TABLE,
    ENTITY_MENTIONS_TABLE,
    ENTITY_MENTIONS_BY_SUBJECT_TABLE,
    ENTITY_MENTIONS_BY_MEMORY_TABLE,
    RELATIONS_BY_SUBJECT_TABLE,
    ENTITY_TRIGRAMS_TABLE,
    ENTITY_BY_TYPE_TABLE,
    ENTITY_VECTORS_TABLE,
    EXTRACTION_QUEUE_TABLE,
    EXTRACTOR_PIPELINE_AUDIT_TABLE,
    FINGERPRINTS_TABLE,
    DEDUP_MAC_KEYS_TABLE,
    FORGET_UNDO_LOG_TABLE,
    MEMORIES_TABLE,
    MEMORIES_BY_SPACE_TIMELINE_TABLE,
    MEMORIES_BY_SCOPE_TABLE,
    MERGE_LOG_TABLE,
    ENTITY_MERGE_AUDIT_OVERFLOW,
    MERGE_REVIEW_QUEUE_TABLE,
    MERGE_REVIEW_BY_STATUS_TABLE,
    RELATION_METADATA_TABLE,
    RELATION_BY_EVIDENCE_TABLE,
    SLOT_VERSIONS_TABLE,
    STATEMENTS_TABLE,
    STATEMENTS_BY_SUBJECT_TABLE,
    STATEMENTS_BY_SUBJECT_ID_TABLE,
    STATEMENTS_BY_CELL_TABLE,
    STATEMENTS_BY_PREDICATE_TABLE,
    STATEMENTS_BY_PREDICATE_ID_TABLE,
    STATEMENTS_BY_OBJECT_ENTITY_TABLE,
    STATEMENTS_BY_EVENT_TIME_TABLE,
    STATEMENTS_BY_EVIDENCE_TABLE,
    STATEMENTS_BY_SESSION_TABLE,
    RELATIONS_BY_SESSION_TABLE,
    STATEMENT_CHAIN_TABLE,
    EVIDENCE_OVERFLOW_TABLE,
    STATEMENT_EMBED_QUEUE_TABLE,
    TEXTS_TABLE
);

/// Every row of every table in the store `db` holds.
///
/// # Errors
/// [`RawRowsError::UnknownTable`] / [`RawRowsError::Multimap`] for a table
/// this module cannot carry — nothing is dumped then — or a redb failure.
pub fn dump(db: &redb::Database) -> Result<Vec<RawRow>, RawRowsError> {
    let rtxn = db.begin_read()?;
    let known = known_tables();
    for handle in rtxn.list_tables()? {
        if !known.contains(&handle.name()) {
            return Err(RawRowsError::UnknownTable(handle.name().to_owned()));
        }
    }
    if let Some(handle) = rtxn.list_multimap_tables()?.next() {
        return Err(RawRowsError::Multimap(handle.name().to_owned()));
    }
    let mut out = Vec::new();
    dump_known(&rtxn, &mut out)?;
    Ok(out)
}

/// Write `rows` into a fresh store at `path`, one transaction.
///
/// # Errors
/// A row naming a table this module does not know, or a redb failure.
pub fn write_store(path: &std::path::Path, rows: &[RawRow]) -> Result<(), RawRowsError> {
    let db = redb::Database::create(path)?;
    let mut by_table: std::collections::BTreeMap<&str, Vec<&RawRow>> =
        std::collections::BTreeMap::new();
    for row in rows {
        by_table.entry(row.table.as_str()).or_default().push(row);
    }
    let wtxn = db.begin_write()?;
    for (name, rows) in &by_table {
        load_known(&wtxn, name, rows)?;
    }
    wtxn.commit()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every table the space level materializes, plus the every-store ones,
    /// is one this module carries — so a new space table cannot be added
    /// without the archive learning it.
    #[test]
    fn every_space_table_is_carried() {
        let known = known_tables();
        for name in super::super::level_table_names(super::super::StoreLevel::Space) {
            assert!(known.contains(&name.as_str()), "{name} is not archived");
        }
    }

    /// A store written from a dump dumps to the same rows.
    #[test]
    fn a_dump_round_trips_through_a_fresh_store() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("a.redb");
        drop(crate::MetadataDb::open_at(&path, crate::StoreLevel::Space).unwrap());
        let rows = dump(&redb::Database::open(&path).unwrap()).unwrap();
        assert!(rows.iter().any(|r| r.table == SCHEMA_META_TABLE.name()));
        let copy = dir.path().join("b.redb");
        write_store(&copy, &rows).unwrap();
        let again = dump(&redb::Database::open(&copy).unwrap()).unwrap();
        assert_eq!(again, rows);
    }
}
