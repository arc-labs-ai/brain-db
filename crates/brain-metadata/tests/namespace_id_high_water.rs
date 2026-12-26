//! A namespace id is never issued twice in one store, whether the store
//! interned it or recorded it from the deployment: recording raises the
//! allocation mark, never lowers it, and an exhausted id space refuses the
//! next intern instead of wrapping or panicking.

use brain_core::NamespaceId;
use brain_metadata::namespace::{
    namespace_intern_or_get, namespace_lookup_by_name, namespace_record, NamespaceOpError,
};
use brain_metadata::tables::materialize_all_tables;
use redb::ReadableDatabase;

fn fresh_db(dir: &tempfile::TempDir) -> redb::Database {
    let db = redb::Database::create(dir.path().join("namespaces.redb")).expect("create");
    let wtxn = db.begin_write().unwrap();
    materialize_all_tables(&wtxn).unwrap();
    wtxn.commit().unwrap();
    db
}

fn write<T>(db: &redb::Database, f: impl FnOnce(&redb::WriteTransaction) -> T) -> T {
    let wtxn = db.begin_write().unwrap();
    let out = f(&wtxn);
    wtxn.commit().unwrap();
    out
}

#[test]
fn recording_a_lower_id_never_lowers_the_allocation_mark() {
    let dir = tempfile::tempdir().unwrap();
    let db = fresh_db(&dir);
    let first = write(&db, |w| namespace_intern_or_get(w, "first", 1)).unwrap();
    write(&db, |w| {
        namespace_record(w, NamespaceId::from(10), "high", 1)
    })
    .unwrap();
    write(&db, |w| namespace_record(w, NamespaceId::from(5), "low", 1)).unwrap();
    let next = write(&db, |w| namespace_intern_or_get(w, "next", 1)).unwrap();
    assert_eq!(first, NamespaceId::from(1));
    assert_eq!(
        next,
        NamespaceId::from(11),
        "the mark stays at the highest id"
    );
}

#[test]
fn recording_the_same_binding_again_is_idempotent_and_conflicting_bindings_are_refused() {
    let dir = tempfile::tempdir().unwrap();
    let db = fresh_db(&dir);
    let id = NamespaceId::from(7);
    write(&db, |w| namespace_record(w, id, "acme", 1)).unwrap();
    write(&db, |w| namespace_record(w, id, "acme", 2)).unwrap();
    assert!(matches!(
        write(&db, |w| namespace_record(w, id, "globex", 3)),
        Err(NamespaceOpError::BindingConflict { .. })
    ));
    assert!(matches!(
        write(&db, |w| namespace_record(
            w,
            NamespaceId::from(8),
            "acme",
            3
        )),
        Err(NamespaceOpError::BindingConflict { .. })
    ));
    let rtxn = db.begin_read().unwrap();
    assert_eq!(namespace_lookup_by_name(&rtxn, "acme").unwrap(), Some(id));
    assert_eq!(namespace_lookup_by_name(&rtxn, "globex").unwrap(), None);
    drop(rtxn);
    assert_eq!(
        write(&db, |w| namespace_intern_or_get(w, "globex", 4)).unwrap(),
        NamespaceId::from(8)
    );
}

#[test]
fn a_new_binding_under_the_system_namespace_id_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let db = fresh_db(&dir);
    assert!(matches!(
        write(&db, |w| namespace_record(
            w,
            NamespaceId::SYSTEM,
            "tenant",
            1
        )),
        Err(NamespaceOpError::BindingConflict { .. })
    ));
    assert_eq!(
        write(&db, |w| namespace_intern_or_get(w, "tenant", 1)).unwrap(),
        NamespaceId::from(1)
    );
}

#[test]
fn interning_after_the_largest_recorded_id_is_refused_instead_of_wrapping() {
    let dir = tempfile::tempdir().unwrap();
    let db = fresh_db(&dir);
    let top = NamespaceId::from(u32::MAX);
    write(&db, |w| namespace_record(w, top, "top", 1)).unwrap();
    assert!(matches!(
        write(&db, |w| namespace_intern_or_get(w, "after", 2)),
        Err(NamespaceOpError::IdSpaceExhausted)
    ));
    // Names the store already binds still resolve.
    assert_eq!(
        write(&db, |w| namespace_intern_or_get(w, "top", 3)).unwrap(),
        top
    );
    let rtxn = db.begin_read().unwrap();
    assert_eq!(namespace_lookup_by_name(&rtxn, "after").unwrap(), None);
}
