//! An id mark is written with the first id a store issues. A store with no
//! mark therefore has issued none and numbers from the bottom; a store with
//! no mark that still holds rows lost its mark, and allocation is refused
//! instead of guessing an id those rows may still carry.

use brain_core::{ExtractorKind, NamespaceId};
use brain_metadata::namespace::{namespace_intern_or_get, namespace_record, NamespaceOpError};
use brain_metadata::tables::audit::EXTRACTOR_AUDIT_BY_EXTRACTOR_TABLE;
use brain_metadata::tables::extractor::EXTRACTOR_ID_HIGH_WATER_TABLE;
use brain_metadata::tables::id_cursor::NAMESPACE_ID_CURSOR_TABLE;
use brain_metadata::tables::materialize_all_tables;
use brain_metadata::tables::scope::DeclScope;
use brain_metadata::{extractor_intern, ExtractorOpError};
use redb::{ReadableDatabase, ReadableTable, TableDefinition, WriteTransaction};

fn fresh_db(dir: &tempfile::TempDir) -> redb::Database {
    let db = redb::Database::create(dir.path().join("marks.redb")).expect("create");
    let wtxn = db.begin_write().unwrap();
    materialize_all_tables(&wtxn).unwrap();
    wtxn.commit().unwrap();
    db
}

fn write<T>(db: &redb::Database, f: impl FnOnce(&WriteTransaction) -> T) -> T {
    let wtxn = db.begin_write().unwrap();
    let out = f(&wtxn);
    wtxn.commit().unwrap();
    out
}

fn mark(db: &redb::Database, table: TableDefinition<'static, (), u32>) -> Option<u32> {
    let rtxn = db.begin_read().unwrap();
    let opened = rtxn.open_table(table).unwrap();
    opened.get(&()).unwrap().map(|value| value.value())
}

fn drop_mark(db: &redb::Database, table: TableDefinition<'static, (), u32>) {
    write(db, |w| {
        w.open_table(table).unwrap().remove(&()).unwrap();
    });
}

fn declare(w: &WriteTransaction, name: &str) -> Result<u32, ExtractorOpError> {
    extractor_intern(
        w,
        DeclScope::base("acme"),
        name,
        ExtractorKind::Pattern,
        1,
        name.as_bytes().to_vec(),
        1,
    )
    .map(|id| id.raw())
}

#[test]
fn an_unmarked_store_with_no_rows_issues_namespace_and_extractor_id_one_and_marks_it() {
    let dir = tempfile::tempdir().unwrap();
    let db = fresh_db(&dir);
    let namespace = write(&db, |w| namespace_intern_or_get(w, "acme", 1)).unwrap();
    let extractor = write(&db, |w| declare(w, "reader")).unwrap();
    assert_eq!(namespace, NamespaceId::from(1));
    assert_eq!(mark(&db, NAMESPACE_ID_CURSOR_TABLE), Some(1));
    assert_eq!(extractor, 1);
    assert_eq!(mark(&db, EXTRACTOR_ID_HIGH_WATER_TABLE), Some(1));
}

#[test]
fn a_store_that_lost_its_extractor_mark_under_live_extractors_refuses_the_next_id() {
    let dir = tempfile::tempdir().unwrap();
    let db = fresh_db(&dir);
    write(&db, |w| declare(w, "reader")).unwrap();
    drop_mark(&db, EXTRACTOR_ID_HIGH_WATER_TABLE);
    let refused = write(&db, |w| declare(w, "writer"));
    assert!(
        matches!(refused, Err(ExtractorOpError::IdMarkLost)),
        "{refused:?}"
    );
    assert_eq!(
        mark(&db, EXTRACTOR_ID_HIGH_WATER_TABLE),
        None,
        "nothing is written"
    );
}

#[test]
fn a_store_that_lost_its_extractor_mark_under_audit_rows_alone_refuses_the_next_id() {
    let dir = tempfile::tempdir().unwrap();
    let db = fresh_db(&dir);
    write(&db, |w| {
        w.open_table(EXTRACTOR_AUDIT_BY_EXTRACTOR_TABLE)
            .unwrap()
            .insert(&(4, [9u8; 16]), &())
            .unwrap();
    });
    let refused = write(&db, |w| declare(w, "reader"));
    assert!(
        matches!(refused, Err(ExtractorOpError::IdMarkLost)),
        "{refused:?}"
    );
}

#[test]
fn a_store_that_lost_its_namespace_mark_refuses_interning_and_new_recordings() {
    let dir = tempfile::tempdir().unwrap();
    let db = fresh_db(&dir);
    write(&db, |w| namespace_intern_or_get(w, "acme", 1)).unwrap();
    drop_mark(&db, NAMESPACE_ID_CURSOR_TABLE);
    let interned = write(&db, |w| namespace_intern_or_get(w, "globex", 1));
    assert!(
        matches!(interned, Err(NamespaceOpError::IdMarkLost)),
        "{interned:?}"
    );
    let recorded = write(&db, |w| {
        namespace_record(w, NamespaceId::from(9), "initech", 1)
    });
    assert!(
        matches!(recorded, Err(NamespaceOpError::IdMarkLost)),
        "{recorded:?}"
    );
    assert_eq!(
        write(&db, |w| namespace_intern_or_get(w, "acme", 1)).unwrap(),
        NamespaceId::from(1),
        "an existing binding still resolves"
    );
}

#[test]
fn recording_the_first_binding_of_an_unmarked_store_marks_its_id() {
    let dir = tempfile::tempdir().unwrap();
    let db = fresh_db(&dir);
    write(&db, |w| {
        namespace_record(w, NamespaceId::from(7), "acme", 1)
    })
    .unwrap();
    assert_eq!(mark(&db, NAMESPACE_ID_CURSOR_TABLE), Some(7));
    let next = write(&db, |w| namespace_intern_or_get(w, "globex", 1)).unwrap();
    assert_eq!(next, NamespaceId::from(8));
}
