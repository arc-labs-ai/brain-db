use brain_core::ExtractorKind;
use brain_metadata::extractor::ops::{
    extractor_intern, extractor_replace_system_definition, ExtractorOpError,
};
use brain_metadata::system_schema::SYSTEM_SCHEMA_NAMESPACE;
use brain_metadata::tables::extractor::{EXTRACTORS_BY_SCOPE_TABLE, EXTRACTORS_TABLE};
use brain_metadata::tables::scope::SPACE_BASE;
use brain_metadata::DeclScope;
use redb::{Database, StorageError, TableHandle};

#[test]
fn extractor_intern_reports_corruption_when_index_row_is_missing() {
    let dir = tempfile::tempdir().unwrap();
    let db = Database::create(dir.path().join("extractors.redb")).unwrap();
    let space = [7; 16];

    let wtxn = db.begin_write().unwrap();
    let id = extractor_intern(
        &wtxn,
        DeclScope::space("acme", space),
        "invoices",
        ExtractorKind::Pattern,
        1,
        vec![42],
        0,
    )
    .unwrap()
    .raw();
    wtxn.commit().unwrap();

    let wtxn = db.begin_write().unwrap();
    assert!(wtxn
        .open_table(EXTRACTORS_TABLE)
        .unwrap()
        .remove(&id)
        .unwrap()
        .is_some());
    wtxn.commit().unwrap();

    let wtxn = db.begin_write().unwrap();
    let error = extractor_intern(
        &wtxn,
        DeclScope::space("acme", space),
        "invoices",
        ExtractorKind::Pattern,
        1,
        vec![42],
        0,
    )
    .unwrap_err();
    let ExtractorOpError::Storage(StorageError::Corrupted(detail)) = error else {
        panic!("expected a typed corruption error, got {error:?}");
    };
    assert_eq!(
        detail,
        format!(
            "{} key ({space:?}, \"acme:invoices\") points to missing {} key {id}",
            EXTRACTORS_BY_SCOPE_TABLE.name(),
            EXTRACTORS_TABLE.name(),
        ),
    );
}

#[test]
fn extractor_replace_system_definition_reports_corruption_when_index_row_is_missing() {
    let dir = tempfile::tempdir().unwrap();
    let db = Database::create(dir.path().join("extractors.redb")).unwrap();
    let namespace = SYSTEM_SCHEMA_NAMESPACE;
    let name = "invoices";

    let wtxn = db.begin_write().unwrap();
    let id = extractor_intern(
        &wtxn,
        DeclScope::base(namespace),
        name,
        ExtractorKind::Pattern,
        1,
        vec![42],
        0,
    )
    .unwrap()
    .raw();
    wtxn.commit().unwrap();

    let wtxn = db.begin_write().unwrap();
    assert!(wtxn
        .open_table(EXTRACTORS_TABLE)
        .unwrap()
        .remove(&id)
        .unwrap()
        .is_some());
    wtxn.commit().unwrap();

    let wtxn = db.begin_write().unwrap();
    let error = extractor_replace_system_definition(
        &wtxn,
        namespace,
        name,
        ExtractorKind::Pattern,
        2,
        vec![43],
    )
    .unwrap_err();
    let ExtractorOpError::Storage(StorageError::Corrupted(detail)) = error else {
        panic!("expected a typed corruption error, got {error:?}");
    };
    let qname = format!("{namespace}:{name}");
    assert_eq!(
        detail,
        format!(
            "{} key ({SPACE_BASE:?}, {qname:?}) points to missing {} key {id}",
            EXTRACTORS_BY_SCOPE_TABLE.name(),
            EXTRACTORS_TABLE.name(),
        ),
    );
}
