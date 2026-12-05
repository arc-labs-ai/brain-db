//! Locks down that metadata identifiers remain above deleted rows and never
//! change the meaning of surviving rows.

use brain_core::{KindCardinality, StatementKind, TemporalModel};
use brain_metadata::kind_intern;
use brain_metadata::namespace::namespace_intern_or_get;
use brain_metadata::tables::{
    kind::{KINDS_BY_BYTE_TABLE, KINDS_TABLE},
    materialize_all_tables,
    namespace::{NAMESPACES_TABLE, NAMESPACE_BY_NAME_TABLE},
};

fn fresh_db(dir: &tempfile::TempDir) -> redb::Database {
    let db = redb::Database::create(dir.path().join("test.redb")).expect("create");
    let wtxn = db.begin_write().unwrap();
    materialize_all_tables(&wtxn).unwrap();
    wtxn.commit().unwrap();
    db
}

#[test]
fn namespace_cursor_survives_highest_row_deletion() {
    let dir = tempfile::tempdir().unwrap();
    let db = fresh_db(&dir);
    let wtxn = db.begin_write().unwrap();
    let first = namespace_intern_or_get(&wtxn, "first", 1).unwrap();
    let second = namespace_intern_or_get(&wtxn, "second", 1).unwrap();
    let third = namespace_intern_or_get(&wtxn, "third", 1).unwrap();
    assert!(first < second && second < third);
    {
        let mut rows = wtxn.open_table(NAMESPACES_TABLE).unwrap();
        rows.remove(&third.raw()).unwrap();
        let mut names = wtxn.open_table(NAMESPACE_BY_NAME_TABLE).unwrap();
        names.remove("third").unwrap();
    }
    let fourth = namespace_intern_or_get(&wtxn, "fourth", 1).unwrap();
    assert!(fourth > first && fourth > second && fourth > third);
    assert_eq!(namespace_intern_or_get(&wtxn, "first", 1).unwrap(), first);
    assert_eq!(namespace_intern_or_get(&wtxn, "second", 1).unwrap(), second);
}

#[test]
fn kind_cursor_survives_highest_row_deletion() {
    let dir = tempfile::tempdir().unwrap();
    let db = fresh_db(&dir);
    let wtxn = db.begin_write().unwrap();
    let intern = |name: &str| {
        kind_intern(
            &wtxn,
            "acme",
            name,
            KindCardinality::Set,
            TemporalModel::Atemporal,
            false,
            "",
            1,
            1,
        )
        .unwrap()
    };
    let first = intern("first");
    let second = intern("second");
    let third = intern("third");
    let (
        StatementKind::Custom(first_byte),
        StatementKind::Custom(second_byte),
        StatementKind::Custom(third_byte),
    ) = (first, second, third)
    else {
        panic!("expected custom kinds")
    };
    assert!(first_byte < second_byte && second_byte < third_byte);
    {
        let mut rows = wtxn.open_table(KINDS_TABLE).unwrap();
        rows.remove("acme:third").unwrap();
        let mut bytes = wtxn.open_table(KINDS_BY_BYTE_TABLE).unwrap();
        bytes.remove(third_byte).unwrap();
    }
    let fourth = intern("fourth");
    let StatementKind::Custom(fourth_byte) = fourth else {
        panic!("expected custom kind")
    };
    assert!(fourth_byte > first_byte && fourth_byte > second_byte && fourth_byte > third_byte);
    assert_eq!(intern("first"), first);
    assert_eq!(intern("second"), second);
}
