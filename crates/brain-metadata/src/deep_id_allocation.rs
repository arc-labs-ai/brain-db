//! Identifier allocation: no id space in this crate ever hands out a number a
//! durable row still answers to.
//!
//! Every allocator here is a persisted high-water mark, advanced inside the
//! caller's write transaction:
//!
//! | id space | mark | when the mark row is absent |
//! |---|---|---|
//! | predicate | `predicate_id_high_water` (u32) | refused if a registry row, embedding, statement or contradiction audit names an id |
//! | relation type | `relation_type_id_high_water` (u32) | refused if a registry row, embedding, typed edge or relation sidecar names an id |
//! | extractor | `extractor_id_high_water` (u32) | refused if an extractor or extraction-audit row exists |
//! | entity type | `entity_type_id_cursor` (u32) | refused if the registry holds an entity type |
//! | namespace | `namespace_id_cursor` (u32) | refused if a non-system namespace binding exists |
//! | custom statement kind | `kind_byte_cursor` (u8) | refused if the registry holds a custom kind |
//! | arena slot | `arena_slot_cursor` (u64) + first-run witness | refused when the witness says a cursor existed |
//! | MemoryId version | `slot_versions` (u32 per slot, namespace store) | absent row is version 1 |
//!
//! What each section proves, reading the rows back rather than trusting the
//! returned id:
//!
//! - the first allocation on an empty store;
//! - drop or erase the highest id, reopen the store, allocate: the new id is
//!   above every id any row still carries;
//! - drop a middle id: the mark does not move down;
//! - allocations inside one transaction, across racing transactions, and in a
//!   transaction that is rolled back;
//! - the ceiling: the last id is handed out and the next refuses rather than
//!   wraps;
//! - a store whose mark row is gone while rows still name an issued id: refused.
//!
//! Session ids are not here: the engine never mints one. A session id is the
//! caller's `u64`, upserted by `touch_session_row`, so there is no allocator to
//! reuse an id.

#![cfg(not(miri))]

use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::Arc;

use brain_core::{
    Cardinality, EdgeKindRef, EntityId, ExtractorKind, KindCardinality, MemoryId, NamespaceId,
    NodeRef, RelationTypeId, StatementKind, TemporalModel, MAX_SLOT_INDEX,
};
use brain_storage::wal::payload::ReclaimPayload;
use redb::{Database, ReadableDatabase, ReadableTable, TableDefinition, WriteTransaction};

use crate::entity::types::{entity_type_intern, EntityTypeOpError};
use crate::extractor::ops::{extractor_drop_declared, extractor_intern, ExtractorOpError};
use crate::namespace::{
    namespace_intern_or_get, namespace_lookup_by_name, namespace_name, namespace_record,
    NamespaceOpError,
};
use crate::relation::types::{
    relation_type_drop_one, relation_type_intern, relation_type_intern_or_get, RelationTypeOpError,
};
use crate::schema::kind::{kind_intern, KindOpError};
use crate::schema::predicate::{
    predicate_drop_one, predicate_intern, predicate_intern_or_get, ObjectConstraint,
    PredicateOpError,
};
use crate::tables::audit::EXTRACTOR_AUDIT_BY_EXTRACTOR_TABLE;
use crate::tables::edge::{EdgeData, EdgeKey, EDGES_TABLE};
use crate::tables::entity_type::{ENTITY_TYPES_BY_SCOPE_TABLE, ENTITY_TYPES_TABLE};
use crate::tables::extractor::{EXTRACTORS_TABLE, EXTRACTOR_ID_HIGH_WATER_TABLE};
use crate::tables::id_cursor::{
    reserve_arena_slot_run, ArenaSlotError, ARENA_SLOT_CURSOR_TABLE,
    ARENA_SLOT_CURSOR_WITNESS_TABLE, ENTITY_TYPE_ID_CURSOR_TABLE, KIND_BYTE_CURSOR_TABLE,
    NAMESPACE_ID_CURSOR_TABLE,
};
use crate::tables::kind::KINDS_BY_BYTE_TABLE;
use crate::tables::memory::MEMORIES_TABLE;
use crate::tables::namespace::NAMESPACES_TABLE;
use crate::tables::predicate::{PREDICATES_TABLE, PREDICATE_ID_HIGH_WATER_TABLE};
use crate::tables::relation_type::{RELATION_TYPES_TABLE, RELATION_TYPE_ID_HIGH_WATER_TABLE};
use crate::tables::scope::{DeclScope, RowScope, TypeScope, SPACE_BASE};
use crate::tables::slot_version::{
    retire_slot, version_for_next_occupant, SlotVersionError, SLOT_VERSIONS_TABLE,
};
use crate::tables::statement::STATEMENTS_BY_PREDICATE_ID_TABLE;
use crate::MetadataDb;

const T0: u64 = 1_700_000_000_000_000_000;
const SPACE_A: [u8; 16] = [0xA1; 16];
const SPACE_B: [u8; 16] = [0xB2; 16];

// ---------------------------------------------------------------------------
// Store fixtures.
// ---------------------------------------------------------------------------

/// A metadata store on disk that a test can close and open again, so a mark
/// is read back from the file rather than from a live handle.
struct Store {
    dir: tempfile::TempDir,
    file: &'static str,
    db: Option<MetadataDb>,
}

impl Store {
    fn new() -> Self {
        Self::named("metadata.redb")
    }

    fn named(file: &'static str) -> Self {
        let dir = tempfile::tempdir().expect("tempdir");
        let db = open_store(dir.path().join(file));
        Self {
            dir,
            file,
            db: Some(db),
        }
    }

    /// A second store file beside this one, as a shard store and a
    /// namespace store sit beside each other.
    fn sibling(&self, file: &'static str) -> Sibling {
        Sibling {
            path: self.dir.path().join(file),
            db: Some(open_store(self.dir.path().join(file))),
        }
    }

    fn db(&self) -> &MetadataDb {
        self.db.as_ref().expect("the store is open")
    }

    fn reopen(&mut self) {
        drop(self.db.take());
        self.db = Some(open_store(self.dir.path().join(self.file)));
    }
}

/// A second store file inside a [`Store`]'s directory; the [`Store`] must
/// outlive it.
struct Sibling {
    path: PathBuf,
    db: Option<MetadataDb>,
}

impl Sibling {
    fn db(&self) -> &MetadataDb {
        self.db.as_ref().expect("the sibling store is open")
    }

    fn reopen(&mut self) {
        drop(self.db.take());
        self.db = Some(open_store(self.path.clone()));
    }
}

fn open_store(path: PathBuf) -> MetadataDb {
    MetadataDb::open(path)
        .expect("open metadata store")
        .with_entity_keys(Arc::new(
            crate::tables::entity_mention::fixture_entity_keys(),
        ))
        .with_space_keys(Arc::new(crate::registry::keys::InMemorySpaceKeys::new()))
}

/// Run `f` in one committed write transaction on `db`.
fn write<R>(db: &MetadataDb, f: impl FnOnce(&WriteTransaction) -> R) -> R {
    let wtxn = db.write_txn().expect("write txn");
    let out = f(&wtxn);
    wtxn.commit().expect("commit");
    out
}

/// Run `f` in one committed write transaction on a raw store.
fn write_raw<R>(db: &Database, f: impl FnOnce(&WriteTransaction) -> R) -> R {
    let wtxn = db.begin_write().expect("write txn");
    let out = f(&wtxn);
    wtxn.commit().expect("commit");
    out
}

/// An empty store with every table materialized and nothing seeded: no
/// system schema, no mark rows.
fn empty_store() -> (tempfile::TempDir, Database) {
    let dir = tempfile::tempdir().expect("tempdir");
    let db = crate::tables::fresh_db(&dir);
    (dir, db)
}

fn mark_u32(wtxn: &WriteTransaction, table: TableDefinition<'static, (), u32>) -> Option<u32> {
    let opened = wtxn.open_table(table).expect("mark table");
    let value = opened.get(&()).expect("mark row").map(|g| g.value());
    value
}

fn stored_mark_u32(db: &MetadataDb, table: TableDefinition<'static, (), u32>) -> Option<u32> {
    let rtxn = db.read_txn().expect("read txn");
    let opened = rtxn.open_table(table).expect("mark table");
    let value = opened.get(&()).expect("mark row").map(|g| g.value());
    value
}

fn set_mark_u32(wtxn: &WriteTransaction, table: TableDefinition<'static, (), u32>, value: u32) {
    wtxn.open_table(table)
        .expect("mark table")
        .insert(&(), &value)
        .expect("set mark");
}

/// Remove a singleton mark row, leaving the store as one written before the
/// mark existed.
fn remove_mark<V: redb::Value + 'static>(
    wtxn: &WriteTransaction,
    table: TableDefinition<'static, (), V>,
) {
    let mut opened = wtxn.open_table(table).expect("mark table");
    opened.remove(&()).expect("remove mark");
}

fn registry_keys(
    db: &MetadataDb,
    table: TableDefinition<'static, u32, impl redb::Value + 'static>,
) -> HashSet<u32> {
    let rtxn = db.read_txn().expect("read txn");
    let opened = rtxn.open_table(table).expect("registry");
    let mut keys = HashSet::new();
    for entry in opened.iter().expect("iterate registry") {
        let (key, _) = entry.expect("registry row");
        keys.insert(key.value());
    }
    keys
}

fn strictly_ascending(ids: &[u32]) -> bool {
    ids.windows(2).all(|pair| pair[1] > pair[0])
}

// ---------------------------------------------------------------------------
// Predicates.
// ---------------------------------------------------------------------------

mod predicate {
    use super::*;

    fn declare(wtxn: &WriteTransaction, scope: DeclScope<'_>, name: &str) -> u32 {
        predicate_intern(
            wtxn,
            scope,
            name,
            Some(StatementKind::Fact),
            ObjectConstraint::ANY,
            1,
            "",
            false,
            T0,
        )
        .expect("declare predicate")
        .raw()
    }

    fn coin(wtxn: &WriteTransaction, scope: DeclScope<'_>, name: &str) -> u32 {
        predicate_intern_or_get(wtxn, scope, name, 1, T0)
            .expect("coin predicate")
            .raw()
    }

    fn drop_declared(db: &MetadataDb, scope: DeclScope<'_>, name: &str) -> u32 {
        write(db, |w| predicate_drop_one(w, scope, name))
            .expect("drop predicate")
            .expect("the predicate was declared in this scope")
            .raw()
    }

    /// A statement row that keeps naming `predicate` after its registry row
    /// is gone.
    fn cite(wtxn: &WriteTransaction, predicate: u32, statement: u8) {
        let mut statement_id = [0u8; 16];
        statement_id[15] = statement;
        wtxn.open_table(STATEMENTS_BY_PREDICATE_ID_TABLE)
            .expect("statements by predicate")
            .insert(&(1u32, SPACE_BASE, predicate, statement_id), &())
            .expect("cite predicate");
    }

    fn cited_predicates(db: &MetadataDb) -> HashSet<u32> {
        let rtxn = db.read_txn().expect("read txn");
        let t = rtxn
            .open_table(STATEMENTS_BY_PREDICATE_ID_TABLE)
            .expect("statements by predicate");
        let mut out = HashSet::new();
        for entry in t.iter().expect("iterate") {
            let (k, _) = entry.expect("row");
            out.insert(k.value().2);
        }
        out
    }

    #[test]
    fn the_first_predicate_on_an_empty_store_is_id_one() {
        let (_dir, db) = empty_store();
        let (id, mark) = write_raw(&db, |w| {
            let id = declare(w, DeclScope::base("acme"), "alpha");
            (id, mark_u32(w, PREDICATE_ID_HIGH_WATER_TABLE))
        });
        assert_eq!(id, 1, "an empty store numbers its first predicate 1");
        assert_eq!(mark, Some(1), "the mark records the id it handed out");
    }

    #[test]
    fn dropping_the_highest_predicate_then_reopening_never_reissues_its_id() {
        let mut store = Store::new();
        let (a, b, c) = write(store.db(), |w| {
            let ids = (
                declare(w, DeclScope::base("acme"), "alpha"),
                declare(w, DeclScope::base("acme"), "beta"),
                declare(w, DeclScope::base("acme"), "gamma"),
            );
            cite(w, ids.2, 1);
            ids
        });
        assert_eq!(
            drop_declared(store.db(), DeclScope::base("acme"), "gamma"),
            c
        );
        assert!(!registry_keys(store.db(), PREDICATES_TABLE).contains(&c));

        store.reopen();

        let (d, e) = write(store.db(), |w| {
            (
                declare(w, DeclScope::base("acme"), "delta"),
                coin(w, DeclScope::base("acme"), "epsilon"),
            )
        });
        assert!(
            d > c && e > d,
            "ids after a reopen continue above the dropped id: {a} {b} {c} -> {d} {e}"
        );
        assert!(
            cited_predicates(store.db()).contains(&c),
            "the statement still names the dropped predicate"
        );
        assert!(
            !registry_keys(store.db(), PREDICATES_TABLE).contains(&c),
            "no live predicate answers to the id a statement still carries"
        );
        assert_eq!(
            stored_mark_u32(store.db(), PREDICATE_ID_HIGH_WATER_TABLE),
            Some(e)
        );
    }

    #[test]
    fn dropping_a_middle_predicate_retires_it_without_lowering_the_mark() {
        let store = Store::new();
        let (_, b, c) = write(store.db(), |w| {
            (
                declare(w, DeclScope::base("acme"), "alpha"),
                declare(w, DeclScope::base("acme"), "beta"),
                declare(w, DeclScope::base("acme"), "gamma"),
            )
        });
        assert_eq!(
            drop_declared(store.db(), DeclScope::base("acme"), "beta"),
            b
        );
        assert_eq!(
            stored_mark_u32(store.db(), PREDICATE_ID_HIGH_WATER_TABLE),
            Some(c)
        );

        let d = write(store.db(), |w| declare(w, DeclScope::base("acme"), "delta"));
        assert_eq!(
            d,
            c + 1,
            "the gap a dropped middle id leaves is never refilled"
        );
    }

    #[test]
    fn declaring_and_coining_advance_one_shared_mark() {
        let store = Store::new();
        let ids = write(store.db(), |w| {
            vec![
                declare(w, DeclScope::base("acme"), "alpha"),
                coin(w, DeclScope::base("acme"), "beta"),
                declare(w, DeclScope::space("acme", SPACE_A), "gamma"),
                coin(w, DeclScope::space("acme", SPACE_A), "delta"),
            ]
        });
        assert!(
            strictly_ascending(&ids),
            "both write paths draw from one mark: {ids:?}"
        );
        assert_eq!(
            stored_mark_u32(store.db(), PREDICATE_ID_HIGH_WATER_TABLE),
            ids.last().copied()
        );
    }

    #[test]
    fn allocations_inside_one_transaction_are_distinct_and_ascending() {
        let store = Store::new();
        let ids: Vec<u32> = write(store.db(), |w| {
            (0..12)
                .map(|i| declare(w, DeclScope::base("acme"), &format!("p_{i}")))
                .collect()
        });
        assert!(strictly_ascending(&ids), "{ids:?}");
        assert_eq!(ids.iter().collect::<HashSet<_>>().len(), ids.len());
        let keys = registry_keys(store.db(), PREDICATES_TABLE);
        assert!(
            ids.iter().all(|id| keys.contains(id)),
            "every id has its row"
        );
    }

    #[test]
    fn a_rolled_back_allocation_leaves_the_mark_where_it_was() {
        let store = Store::new();
        let before = write(store.db(), |w| declare(w, DeclScope::base("acme"), "alpha"));
        {
            let wtxn = store.db().write_txn().expect("write txn");
            declare(&wtxn, DeclScope::base("acme"), "beta");
            declare(&wtxn, DeclScope::base("acme"), "gamma");
            wtxn.abort().expect("abort");
        }
        assert_eq!(
            stored_mark_u32(store.db(), PREDICATE_ID_HIGH_WATER_TABLE),
            Some(before),
            "the mark rolls back with the rows it numbered"
        );
        let keys = registry_keys(store.db(), PREDICATES_TABLE);
        assert!(
            keys.iter().all(|k| *k <= before),
            "no row of the rolled-back transaction survives, so its numbers are unreferenced"
        );
    }

    #[test]
    fn racing_writers_never_receive_the_same_predicate_id() {
        let (_dir, db) = empty_store();
        let ids: Vec<u32> = std::thread::scope(|s| {
            let handles: Vec<_> = (0..4)
                .map(|t| {
                    let db = &db;
                    s.spawn(move || {
                        (0..5)
                            .map(|i| {
                                write_raw(db, |w| {
                                    declare(w, DeclScope::base("acme"), &format!("t{t}_{i}"))
                                })
                            })
                            .collect::<Vec<u32>>()
                    })
                })
                .collect();
            handles
                .into_iter()
                .flat_map(|h| h.join().expect("writer thread"))
                .collect()
        });
        let unique: HashSet<u32> = ids.iter().copied().collect();
        assert_eq!(
            unique.len(),
            20,
            "twenty commits, twenty distinct ids: {ids:?}"
        );
        assert_eq!(unique, (1..=20).collect::<HashSet<u32>>());
    }

    #[test]
    fn predicate_ids_are_one_space_across_namespaces_and_spaces() {
        let store = Store::new();
        let ids = write(store.db(), |w| {
            vec![
                declare(w, DeclScope::base("acme"), "owns"),
                declare(w, DeclScope::base("globex"), "owns"),
                declare(w, DeclScope::space("acme", SPACE_A), "owns"),
                declare(w, DeclScope::space("acme", SPACE_B), "owns"),
            ]
        });
        assert_eq!(
            ids.iter().collect::<HashSet<_>>().len(),
            4,
            "one name in four scopes is four rows under four ids: {ids:?}"
        );
    }

    #[test]
    #[should_panic(expected = "PredicateId space exhausted")]
    fn the_last_predicate_id_is_u32_max_and_the_next_refuses_to_wrap() {
        let (_dir, db) = empty_store();
        write_raw(&db, |w| {
            set_mark_u32(w, PREDICATE_ID_HIGH_WATER_TABLE, u32::MAX - 1)
        });
        let last = write_raw(&db, |w| declare(w, DeclScope::base("acme"), "alpha"));
        assert_eq!(last, u32::MAX);
        write_raw(&db, |w| declare(w, DeclScope::base("acme"), "beta"));
    }

    #[test]
    fn a_store_that_lost_its_mark_refuses_while_statements_still_cite_a_dropped_id() {
        let mut store = Store::new();
        let c = write(store.db(), |w| {
            let c = declare(w, DeclScope::base("acme"), "gamma");
            cite(w, c, 7);
            c
        });
        drop_declared(store.db(), DeclScope::base("acme"), "gamma");
        write(store.db(), |w| {
            remove_mark(w, PREDICATE_ID_HIGH_WATER_TABLE)
        });

        store.reopen();

        let refused = write(store.db(), |w| {
            predicate_intern(
                w,
                DeclScope::base("acme"),
                "delta",
                Some(StatementKind::Fact),
                ObjectConstraint::ANY,
                1,
                "",
                false,
                T0,
            )
        });
        assert!(
            matches!(refused, Err(PredicateOpError::IdMarkLost)),
            "statements still cite predicate {c}; with no mark no id is safe to issue: {refused:?}"
        );
    }
}

// ---------------------------------------------------------------------------
// Relation types.
// ---------------------------------------------------------------------------

mod relation_type {
    use super::*;

    fn declare(wtxn: &WriteTransaction, scope: DeclScope<'_>, name: &str) -> u32 {
        relation_type_intern(
            wtxn,
            scope,
            name,
            None,
            None,
            Cardinality::ManyToMany,
            false,
            1,
            "",
            T0,
        )
        .expect("declare relation type")
        .raw()
    }

    fn drop_declared(db: &MetadataDb, name: &str) -> u32 {
        write(db, |w| {
            relation_type_drop_one(w, DeclScope::base("acme"), name)
        })
        .expect("drop relation type")
        .expect("declared in the base scope")
        .raw()
    }

    /// A typed edge that keeps naming `relation_type` after its registry row
    /// is gone.
    fn edge(wtxn: &WriteTransaction, relation_type: u32) {
        let key = EdgeKey {
            from: NodeRef::Entity(EntityId::from_bytes([1u8; 16])),
            kind: EdgeKindRef::Typed(RelationTypeId::from(relation_type)),
            to: NodeRef::Entity(EntityId::from_bytes([2u8; 16])),
            disambiguator: [3u8; 16],
        }
        .encode();
        wtxn.open_table(EDGES_TABLE)
            .expect("edges")
            .insert(key.as_slice(), &EdgeData::new(1.0, 0, 0, T0))
            .expect("typed edge");
    }

    #[test]
    fn the_first_relation_type_on_an_empty_store_is_id_one() {
        let (_dir, db) = empty_store();
        let (id, mark) = write_raw(&db, |w| {
            let id = declare(w, DeclScope::base("acme"), "works_at");
            (id, mark_u32(w, RELATION_TYPE_ID_HIGH_WATER_TABLE))
        });
        assert_eq!(id, 1);
        assert_eq!(mark, Some(1));
    }

    #[test]
    fn dropping_the_highest_relation_type_then_reopening_never_reissues_its_id() {
        let mut store = Store::new();
        let c = write(store.db(), |w| {
            declare(w, DeclScope::base("acme"), "alpha");
            declare(w, DeclScope::base("acme"), "beta");
            let c = declare(w, DeclScope::base("acme"), "gamma");
            edge(w, c);
            c
        });
        assert_eq!(drop_declared(store.db(), "gamma"), c);

        store.reopen();

        let (d, e) = write(store.db(), |w| {
            (
                declare(w, DeclScope::base("acme"), "delta"),
                relation_type_intern_or_get(w, DeclScope::base("acme"), "epsilon", 1, T0)
                    .expect("coin relation type")
                    .raw(),
            )
        });
        assert!(d > c && e > d, "{c} -> {d} {e}");
        assert!(!registry_keys(store.db(), RELATION_TYPES_TABLE).contains(&c));
    }

    #[test]
    fn dropping_a_middle_relation_type_retires_it_without_lowering_the_mark() {
        let store = Store::new();
        let (b, c) = write(store.db(), |w| {
            declare(w, DeclScope::base("acme"), "alpha");
            (
                declare(w, DeclScope::base("acme"), "beta"),
                declare(w, DeclScope::base("acme"), "gamma"),
            )
        });
        assert_eq!(drop_declared(store.db(), "beta"), b);
        assert_eq!(
            stored_mark_u32(store.db(), RELATION_TYPE_ID_HIGH_WATER_TABLE),
            Some(c)
        );
        let d = write(store.db(), |w| declare(w, DeclScope::base("acme"), "delta"));
        assert_eq!(d, c + 1);
    }

    #[test]
    fn declaring_and_coining_relation_types_advance_one_shared_mark() {
        let store = Store::new();
        let ids = write(store.db(), |w| {
            vec![
                declare(w, DeclScope::base("acme"), "alpha"),
                relation_type_intern_or_get(w, DeclScope::base("acme"), "beta", 1, T0)
                    .expect("coin")
                    .raw(),
                declare(w, DeclScope::space("acme", SPACE_A), "gamma"),
                relation_type_intern_or_get(w, DeclScope::base("globex"), "delta", 1, T0)
                    .expect("coin")
                    .raw(),
            ]
        });
        assert!(strictly_ascending(&ids), "{ids:?}");
    }

    #[test]
    #[should_panic(expected = "RelationTypeId space exhausted")]
    fn the_last_relation_type_id_is_u32_max_and_the_next_refuses_to_wrap() {
        let (_dir, db) = empty_store();
        write_raw(&db, |w| {
            set_mark_u32(w, RELATION_TYPE_ID_HIGH_WATER_TABLE, u32::MAX - 1)
        });
        let last = write_raw(&db, |w| declare(w, DeclScope::base("acme"), "alpha"));
        assert_eq!(last, u32::MAX);
        write_raw(&db, |w| declare(w, DeclScope::base("acme"), "beta"));
    }

    #[test]
    fn a_store_that_lost_its_mark_refuses_while_edges_still_carry_a_dropped_id() {
        let mut store = Store::new();
        let c = write(store.db(), |w| {
            let c = declare(w, DeclScope::base("acme"), "gamma");
            edge(w, c);
            c
        });
        drop_declared(store.db(), "gamma");
        write(store.db(), |w| {
            remove_mark(w, RELATION_TYPE_ID_HIGH_WATER_TABLE)
        });

        store.reopen();

        let refused = write(store.db(), |w| {
            relation_type_intern(
                w,
                DeclScope::base("acme"),
                "delta",
                None,
                None,
                Cardinality::ManyToMany,
                false,
                1,
                "",
                T0,
            )
        });
        assert!(
            matches!(refused, Err(RelationTypeOpError::IdMarkLost)),
            "a typed edge still carries relation type {c}; with no mark no id is safe to issue: {refused:?}"
        );
    }
}

// ---------------------------------------------------------------------------
// Extractors.
// ---------------------------------------------------------------------------

mod extractor {
    use super::*;

    fn declare(wtxn: &WriteTransaction, scope: DeclScope<'_>, name: &str, blob: &[u8]) -> u32 {
        extractor_intern(
            wtxn,
            scope,
            name,
            ExtractorKind::Pattern,
            1,
            blob.to_vec(),
            T0,
        )
        .expect("declare extractor")
        .raw()
    }

    /// An audit row that keeps crediting `extractor` after its registry row
    /// is gone.
    fn audit(wtxn: &WriteTransaction, extractor: u32) {
        wtxn.open_table(EXTRACTOR_AUDIT_BY_EXTRACTOR_TABLE)
            .expect("audit by extractor")
            .insert(&(extractor, [9u8; 16]), &())
            .expect("audit row");
    }

    #[test]
    fn the_first_extractor_on_an_empty_store_is_id_one() {
        let (_dir, db) = empty_store();
        let (id, mark) = write_raw(&db, |w| {
            let id = declare(w, DeclScope::base("acme"), "reader", b"blob");
            (id, mark_u32(w, EXTRACTOR_ID_HIGH_WATER_TABLE))
        });
        assert_eq!(id, 1);
        assert_eq!(mark, Some(1));
    }

    #[test]
    fn dropping_the_highest_extractor_then_reopening_never_reissues_its_id() {
        let mut store = Store::new();
        let c = write(store.db(), |w| {
            declare(w, DeclScope::base("acme"), "alpha", b"a");
            declare(w, DeclScope::base("acme"), "beta", b"b");
            let c = declare(w, DeclScope::space("acme", SPACE_A), "gamma", b"c");
            audit(w, c);
            c
        });
        let dropped = write(store.db(), |w| {
            extractor_drop_declared(w, DeclScope::space("acme", SPACE_A))
        })
        .expect("drop space extractors");
        assert_eq!(dropped, 1, "only the space's own extractor goes");

        store.reopen();

        let d = write(store.db(), |w| {
            declare(w, DeclScope::base("acme"), "delta", b"d")
        });
        assert!(d > c, "{c} -> {d}");
        assert!(!registry_keys(store.db(), EXTRACTORS_TABLE).contains(&c));
    }

    #[test]
    fn redeclaring_an_identical_extractor_returns_its_id_without_advancing_the_mark() {
        let store = Store::new();
        let first = write(store.db(), |w| {
            declare(w, DeclScope::base("acme"), "reader", b"x")
        });
        let mark = stored_mark_u32(store.db(), EXTRACTOR_ID_HIGH_WATER_TABLE);
        let again = write(store.db(), |w| {
            declare(w, DeclScope::base("acme"), "reader", b"x")
        });
        assert_eq!(again, first);
        assert_eq!(
            stored_mark_u32(store.db(), EXTRACTOR_ID_HIGH_WATER_TABLE),
            mark
        );
    }

    #[test]
    #[should_panic(expected = "ExtractorId space exhausted")]
    fn the_last_extractor_id_is_u32_max_and_the_next_refuses_to_wrap() {
        let (_dir, db) = empty_store();
        write_raw(&db, |w| {
            set_mark_u32(w, EXTRACTOR_ID_HIGH_WATER_TABLE, u32::MAX - 1)
        });
        let last = write_raw(&db, |w| declare(w, DeclScope::base("acme"), "alpha", b"a"));
        assert_eq!(last, u32::MAX);
        write_raw(&db, |w| declare(w, DeclScope::base("acme"), "beta", b"b"));
    }

    #[test]
    fn a_store_that_lost_its_extractor_mark_refuses_to_allocate_rather_than_reissue() {
        let mut store = Store::new();
        let c = write(store.db(), |w| {
            declare(w, DeclScope::base("acme"), "alpha", b"a");
            let c = declare(w, DeclScope::space("acme", SPACE_A), "gamma", b"c");
            audit(w, c);
            c
        });
        write(store.db(), |w| {
            extractor_drop_declared(w, DeclScope::space("acme", SPACE_A))
        })
        .expect("drop space extractors");
        write(store.db(), |w| {
            remove_mark(w, EXTRACTOR_ID_HIGH_WATER_TABLE)
        });

        store.reopen();

        let refused = write(store.db(), |w| {
            extractor_intern(
                w,
                DeclScope::base("acme"),
                "delta",
                ExtractorKind::Pattern,
                1,
                b"d".to_vec(),
                T0,
            )
        });
        assert!(
            matches!(refused, Err(ExtractorOpError::IdMarkLost)),
            "audit rows still credit extractor {c}; with no mark no id is safe to issue: {refused:?}"
        );
    }
}

// ---------------------------------------------------------------------------
// Entity types.
// ---------------------------------------------------------------------------

mod entity_type {
    use super::*;

    const NS_ACME: u32 = 41;
    const NS_GLOBEX: u32 = 42;

    fn declare(wtxn: &WriteTransaction, scope: TypeScope, name: &str) -> u32 {
        entity_type_intern(wtxn, scope, name, Vec::new(), T0)
            .expect("declare entity type")
            .raw()
    }

    /// Remove a type's registry and scope rows, as a space erase does.
    fn erase(wtxn: &WriteTransaction, scope: TypeScope, name: &str, id: u32) {
        wtxn.open_table(ENTITY_TYPES_TABLE)
            .expect("entity types")
            .remove(&id)
            .expect("remove type row");
        wtxn.open_table(ENTITY_TYPES_BY_SCOPE_TABLE)
            .expect("entity types by scope")
            .remove(&(scope.namespace_id(), scope.space_id(), name))
            .expect("remove scope row");
    }

    #[test]
    fn the_first_entity_type_on_an_empty_store_is_id_one() {
        let (_dir, db) = empty_store();
        let (id, mark) = write_raw(&db, |w| {
            let id = declare(w, TypeScope::base(NS_ACME), "Gadget");
            (id, mark_u32(w, ENTITY_TYPE_ID_CURSOR_TABLE))
        });
        assert_eq!(id, 1);
        assert_eq!(mark, Some(1));
    }

    #[test]
    fn erasing_the_highest_entity_type_then_reopening_never_reissues_its_id() {
        let mut store = Store::new();
        let scope = TypeScope::space(NS_ACME, SPACE_A);
        let c = write(store.db(), |w| {
            declare(w, TypeScope::base(NS_ACME), "Gadget");
            declare(w, scope, "Widget")
        });
        write(store.db(), |w| erase(w, scope, "Widget", c));
        assert!(!registry_keys(store.db(), ENTITY_TYPES_TABLE).contains(&c));

        store.reopen();

        let d = write(store.db(), |w| declare(w, scope, "Widget"));
        assert!(
            d > c,
            "a re-declared name takes a fresh id, never the erased {c}; got {d}"
        );
    }

    #[test]
    fn a_store_that_lost_its_cursor_refuses_while_the_registry_holds_types() {
        let mut store = Store::new();
        let b = write(store.db(), |w| {
            declare(w, TypeScope::base(NS_ACME), "Widget")
        });
        write(store.db(), |w| remove_mark(w, ENTITY_TYPE_ID_CURSOR_TABLE));

        store.reopen();

        let refused = write(store.db(), |w| {
            entity_type_intern(w, TypeScope::base(NS_ACME), "Sprocket", Vec::new(), T0)
        });
        assert!(
            matches!(refused, Err(EntityTypeOpError::IdMarkLost)),
            "the registry holds entity type {b}; with no cursor no id is safe to issue: {refused:?}"
        );
        assert!(
            stored_mark_u32(store.db(), ENTITY_TYPE_ID_CURSOR_TABLE).is_none(),
            "a refused allocation records no cursor"
        );
    }

    #[test]
    fn entity_type_ids_are_one_space_across_namespaces_and_spaces() {
        let store = Store::new();
        let ids = write(store.db(), |w| {
            vec![
                declare(w, TypeScope::base(NS_ACME), "Gadget"),
                declare(w, TypeScope::base(NS_GLOBEX), "Gadget"),
                declare(w, TypeScope::space(NS_ACME, SPACE_A), "Gadget"),
            ]
        });
        assert!(strictly_ascending(&ids), "{ids:?}");
    }

    #[test]
    #[should_panic(expected = "EntityTypeId space exhausted")]
    fn the_last_entity_type_id_is_u32_max_and_the_next_refuses_to_wrap() {
        let (_dir, db) = empty_store();
        write_raw(&db, |w| {
            set_mark_u32(w, ENTITY_TYPE_ID_CURSOR_TABLE, u32::MAX - 1)
        });
        let last = write_raw(&db, |w| declare(w, TypeScope::base(NS_ACME), "Gadget"));
        assert_eq!(last, u32::MAX);
        write_raw(&db, |w| declare(w, TypeScope::base(NS_ACME), "Widget"));
    }
}

// ---------------------------------------------------------------------------
// Namespaces.
// ---------------------------------------------------------------------------

mod namespace {
    use super::*;

    fn intern(wtxn: &WriteTransaction, name: &str) -> u32 {
        namespace_intern_or_get(wtxn, name, T0)
            .expect("intern namespace")
            .raw()
    }

    fn name_of(db: &Database, id: u32) -> Option<String> {
        let rtxn = db.begin_read().expect("read txn");
        namespace_name(&rtxn, NamespaceId::from(id)).expect("namespace name")
    }

    fn id_of(db: &Database, name: &str) -> Option<u32> {
        let rtxn = db.begin_read().expect("read txn");
        namespace_lookup_by_name(&rtxn, name)
            .expect("lookup")
            .map(NamespaceId::raw)
    }

    #[test]
    fn the_system_namespace_is_zero_and_consumes_no_id() {
        let (_dir, db) = empty_store();
        let (system, cursor, first) = write_raw(&db, |w| {
            let system = intern(w, "brain");
            let cursor = mark_u32(w, NAMESPACE_ID_CURSOR_TABLE);
            (system, cursor, intern(w, "acme"))
        });
        assert_eq!(system, NamespaceId::SYSTEM.raw());
        assert_eq!(
            cursor, None,
            "resolving the system namespace writes no cursor"
        );
        assert_eq!(first, 1, "the first user namespace is 1");
    }

    #[test]
    fn namespace_ids_survive_a_reopen_and_a_repeat_intern_does_not_advance() {
        let mut store = Store::new();
        let (acme, globex) = write(store.db(), |w| (intern(w, "acme"), intern(w, "globex")));

        store.reopen();

        let (again, initech) = write(store.db(), |w| (intern(w, "acme"), intern(w, "initech")));
        assert_eq!(again, acme);
        assert_eq!(initech, globex + 1);
        assert_eq!(
            stored_mark_u32(store.db(), NAMESPACE_ID_CURSOR_TABLE),
            Some(initech)
        );
    }

    #[test]
    fn the_last_namespace_id_is_u32_max_and_the_next_refuses_to_wrap() {
        let (_dir, db) = empty_store();
        write_raw(&db, |w| {
            set_mark_u32(w, NAMESPACE_ID_CURSOR_TABLE, u32::MAX - 1)
        });
        let last = write_raw(&db, |w| intern(w, "acme"));
        assert_eq!(last, u32::MAX);
        for _ in 0..2 {
            let refused = write_raw(&db, |w| namespace_intern_or_get(w, "globex", T0));
            assert!(matches!(refused, Err(NamespaceOpError::IdSpaceExhausted)));
        }
        assert_eq!(write_raw(&db, |w| intern(w, "acme")), u32::MAX);
    }

    #[test]
    fn recording_an_id_another_name_holds_is_refused() {
        let (_dir, db) = empty_store();
        let acme = write_raw(&db, |w| intern(w, "acme"));
        let refused = write_raw(&db, |w| {
            namespace_record(w, NamespaceId::from(acme), "globex", T0)
        });
        assert!(matches!(
            refused,
            Err(NamespaceOpError::BindingConflict { .. })
        ));
        assert_eq!(name_of(&db, acme).as_deref(), Some("acme"));
    }

    #[test]
    fn interning_after_a_recorded_namespace_never_takes_its_id() {
        let (_dir, db) = empty_store();
        let acme = write_raw(&db, |w| intern(w, "acme"));
        let recorded = acme + 1;
        write_raw(&db, |w| {
            namespace_record(w, NamespaceId::from(recorded), "globex", T0)
        })
        .expect("record a deployment-allocated id");

        let initech = write_raw(&db, |w| intern(w, "initech"));

        assert_ne!(initech, recorded, "the recorded id {recorded} was reissued");
        assert_eq!(
            name_of(&db, recorded).as_deref(),
            Some("globex"),
            "the recorded namespace row was overwritten"
        );
        assert_eq!(id_of(&db, "globex"), Some(recorded));
        let rtxn = db.begin_read().expect("read txn");
        let rows = rtxn.open_table(NAMESPACES_TABLE).expect("namespaces");
        assert_eq!(
            rows.iter().expect("iterate").count(),
            3,
            "three names, three rows"
        );
    }
}

// ---------------------------------------------------------------------------
// Custom statement kinds.
// ---------------------------------------------------------------------------

mod kind {
    use super::*;

    fn declare(wtxn: &WriteTransaction, name: &str) -> Result<u8, KindOpError> {
        kind_intern(
            wtxn,
            "acme",
            name,
            KindCardinality::Set,
            TemporalModel::Event,
            false,
            "",
            1,
            T0,
        )
        .map(StatementKind::as_u8)
    }

    fn cursor(wtxn: &WriteTransaction) -> Option<u8> {
        let t = wtxn
            .open_table(KIND_BYTE_CURSOR_TABLE)
            .expect("kind cursor");
        let v = t.get(&()).expect("cursor row").map(|g| g.value());
        v
    }

    #[test]
    fn the_first_custom_kind_is_the_first_custom_byte() {
        let (_dir, db) = empty_store();
        let (byte, mark) = write_raw(&db, |w| {
            (declare(w, "investment").expect("kind"), cursor(w))
        });
        assert_eq!(byte, StatementKind::FIRST_CUSTOM_BYTE);
        assert_eq!(mark, Some(StatementKind::FIRST_CUSTOM_BYTE));
    }

    #[test]
    fn kind_bytes_survive_a_reopen_and_a_redeclaration_does_not_advance() {
        let mut store = Store::new();
        let (a, b) = write(store.db(), |w| {
            (
                declare(w, "investment").expect("kind"),
                declare(w, "hiring").expect("kind"),
            )
        });

        store.reopen();

        let (again, c, mark) = write(store.db(), |w| {
            let again = declare(w, "investment").expect("kind");
            let c = declare(w, "layoff").expect("kind");
            (again, c, cursor(w))
        });
        assert_eq!(again, a);
        assert_eq!(c, b + 1);
        assert_eq!(mark, Some(c));
    }

    #[test]
    fn the_last_kind_byte_is_255_and_the_next_declaration_is_refused() {
        let (_dir, db) = empty_store();
        write_raw(&db, |w| {
            w.open_table(KIND_BYTE_CURSOR_TABLE)
                .expect("cursor")
                .insert(&(), &254u8)
                .expect("set cursor");
        });
        let last = write_raw(&db, |w| declare(w, "last").expect("kind"));
        assert_eq!(last, u8::MAX);
        let (refused, mark) = write_raw(&db, |w| (declare(w, "over"), cursor(w)));
        assert!(matches!(refused, Err(KindOpError::Capacity)));
        assert_eq!(
            mark,
            Some(u8::MAX),
            "a refusal leaves the cursor at the ceiling"
        );
        let rtxn = db.begin_read().expect("read txn");
        let by_byte = rtxn.open_table(KINDS_BY_BYTE_TABLE).expect("kinds by byte");
        assert_eq!(
            by_byte
                .get(u8::MAX)
                .expect("row")
                .map(|g| g.value().to_string())
                .as_deref(),
            Some("acme:last"),
            "byte 255 still names the kind it was given to"
        );
    }

    #[test]
    fn a_store_without_a_kind_cursor_but_with_registered_kinds_refuses_a_declaration() {
        let (_dir, db) = empty_store();
        write_raw(&db, |w| {
            declare(w, "investment").expect("kind");
            declare(w, "hiring").expect("kind");
        });
        write_raw(&db, |w| remove_mark(w, KIND_BYTE_CURSOR_TABLE));
        let (refused, mark) = write_raw(&db, |w| (declare(w, "layoff"), cursor(w)));
        assert!(
            matches!(refused, Err(KindOpError::IdMarkLost)),
            "a lost mark refuses rather than reseeding from the registry: {refused:?}"
        );
        assert_eq!(mark, None, "a refusal writes no mark");
    }

    #[test]
    fn a_store_without_a_kind_cursor_or_registered_kinds_starts_at_the_first_custom_byte() {
        let (_dir, db) = empty_store();
        write_raw(&db, |w| remove_mark(w, KIND_BYTE_CURSOR_TABLE));
        let byte = write_raw(&db, |w| declare(w, "investment").expect("kind"));
        assert_eq!(byte, StatementKind::FIRST_CUSTOM_BYTE);
    }
}

// ---------------------------------------------------------------------------
// Arena slots and MemoryId versions.
// ---------------------------------------------------------------------------

mod memory_slot {
    use super::*;

    const NS: u32 = 7;

    fn scope() -> RowScope {
        RowScope::from_bytes(NS, SPACE_A)
    }

    fn reserve(db: &MetadataDb, len: u64) -> Result<(u64, u64), ArenaSlotError> {
        let wtxn = db.write_txn().expect("write txn");
        let run = reserve_arena_slot_run(&wtxn, len);
        wtxn.commit().expect("commit");
        run
    }

    fn cursor(db: &MetadataDb) -> Option<u64> {
        let rtxn = db.read_txn().expect("read txn");
        let t = rtxn
            .open_table(ARENA_SLOT_CURSOR_TABLE)
            .expect("slot cursor");
        let v = t.get(&()).expect("cursor row").map(|g| g.value());
        v
    }

    /// Mint the id the writer would give the next memory at `slot`, the way
    /// the writer does: the namespace store's version for that slot.
    fn mint(namespace_store: &MetadataDb, slot: u64) -> Result<MemoryId, SlotVersionError> {
        let rtxn = namespace_store.read_txn().expect("read txn");
        let version = version_for_next_occupant(&rtxn, NamespaceId::from(NS), slot)?;
        Ok(MemoryId::pack(NS, slot, version))
    }

    fn encode(namespace_store: &MetadataDb, slot: u64) -> MemoryId {
        let id = mint(namespace_store, slot).expect("mint");
        write(namespace_store, |w| {
            crate::test_support::write_memory(w, scope(), id).expect("memory row")
        });
        id
    }

    fn reclaim(namespace_store: &MetadataDb, lsn: u64, id: MemoryId) {
        namespace_store
            .apply_reclaim(
                lsn,
                &ReclaimPayload {
                    slot_id: id.slot(),
                    old_version: id.version(),
                    new_version: id.version() + 1,
                    memory_id: id,
                    at_unix_nanos: T0 + lsn,
                },
            )
            .expect("reclaim");
    }

    fn slot_version(namespace_store: &MetadataDb, slot: u64) -> Option<u32> {
        let rtxn = namespace_store.read_txn().expect("read txn");
        let t = rtxn.open_table(SLOT_VERSIONS_TABLE).expect("slot versions");
        let v = t.get(&slot).expect("version row").map(|g| g.value());
        v
    }

    fn memory_row_exists(namespace_store: &MetadataDb, id: MemoryId) -> bool {
        let rtxn = namespace_store.read_txn().expect("read txn");
        let t = rtxn.open_table(MEMORIES_TABLE).expect("memories");
        let present = t.get(&id.to_be_bytes()).expect("memory row").is_some();
        present
    }

    #[test]
    fn the_first_slot_run_on_an_empty_store_starts_at_one() {
        let (_dir, db) = empty_store();
        let run = write_raw(&db, |w| reserve_arena_slot_run(w, 8)).expect("run");
        assert_eq!(run, (1, 8));
    }

    #[test]
    fn a_reserved_run_is_never_reissued_after_a_reopen() {
        let mut shard = Store::named("shard.redb");
        let (_, last) = reserve(shard.db(), 4).expect("run");

        shard.reopen();

        let (first, _) = reserve(shard.db(), 4).expect("run");
        assert_eq!(
            first,
            last + 1,
            "a reopened store continues past the whole earlier run, used or not"
        );
    }

    #[test]
    fn reclaiming_the_highest_slot_then_restarting_never_mints_its_memory_id_again() {
        let mut shard = Store::named("shard.redb");
        let mut tenant = shard.sibling("tenant.redb");
        let (first, last) = reserve(shard.db(), 4).expect("run");
        let issued: Vec<MemoryId> = (first..=last)
            .map(|slot| encode(tenant.db(), slot))
            .collect();
        let highest = *issued.last().expect("four memories");
        reclaim(tenant.db(), 10, highest);
        assert!(!memory_row_exists(tenant.db(), highest));
        assert_eq!(
            slot_version(tenant.db(), highest.slot()),
            Some(highest.version() + 1)
        );

        tenant.reopen();
        shard.reopen();

        let (next_first, _) = reserve(shard.db(), 4).expect("run");
        assert!(
            next_first > highest.slot(),
            "the cursor never hands back the reclaimed slot {}",
            highest.slot()
        );
        let fresh = encode(tenant.db(), next_first);
        let remint = mint(tenant.db(), highest.slot()).expect("the reclaimed slot is free");
        assert!(!issued.contains(&fresh));
        assert_ne!(
            remint, highest,
            "even minted at the reclaimed slot, the id is not byte-identical"
        );
        assert_eq!(remint.version(), highest.version() + 1);
    }

    #[test]
    fn reclaiming_a_middle_slot_retires_its_version_and_leaves_its_neighbours() {
        let shard = Store::named("shard.redb");
        let tenant = shard.sibling("tenant.redb");
        let (first, last) = reserve(shard.db(), 3).expect("run");
        let issued: Vec<MemoryId> = (first..=last)
            .map(|slot| encode(tenant.db(), slot))
            .collect();
        let middle = issued[1];
        reclaim(tenant.db(), 10, middle);

        assert_eq!(
            slot_version(tenant.db(), middle.slot()),
            Some(middle.version() + 1)
        );
        assert!(memory_row_exists(tenant.db(), issued[0]));
        assert!(memory_row_exists(tenant.db(), issued[2]));
        assert!(
            matches!(
                mint(tenant.db(), issued[2].slot()),
                Err(SlotVersionError::SlotOccupied { .. })
            ),
            "a neighbour still holding its memory is never minted over"
        );
        assert_eq!(
            cursor(shard.db()),
            Some(last),
            "a reclaim never moves the cursor"
        );
    }

    #[test]
    fn replaying_a_reclaim_after_a_restart_does_not_move_the_next_version() {
        let shard = Store::named("shard.redb");
        let mut tenant = shard.sibling("tenant.redb");
        let (slot, _) = reserve(shard.db(), 1).expect("run");
        let id = encode(tenant.db(), slot);
        reclaim(tenant.db(), 10, id);

        tenant.reopen();
        reclaim(tenant.db(), 10, id);

        assert_eq!(slot_version(tenant.db(), slot), Some(id.version() + 1));
        assert_eq!(
            mint(tenant.db(), slot).expect("free slot").version(),
            id.version() + 1
        );
    }

    #[test]
    fn a_store_that_lost_its_cursor_and_witness_still_cannot_mint_a_live_or_reclaimed_id() {
        let shard = Store::named("shard.redb");
        let tenant = shard.sibling("tenant.redb");
        let (first, last) = reserve(shard.db(), 2).expect("run");
        let live = encode(tenant.db(), first);
        let gone = encode(tenant.db(), last);
        reclaim(tenant.db(), 10, gone);
        write(shard.db(), |w| {
            remove_mark(w, ARENA_SLOT_CURSOR_TABLE);
            remove_mark(w, ARENA_SLOT_CURSOR_WITNESS_TABLE);
        });

        let (again, _) = reserve(shard.db(), 2).expect("indistinguishable from a fresh store");
        assert_eq!(again, first, "with both rows gone the cursor restarts");
        assert!(matches!(
            mint(tenant.db(), live.slot()),
            Err(SlotVersionError::SlotOccupied { .. })
        ));
        assert_ne!(
            mint(tenant.db(), gone.slot()).expect("reclaimed slot"),
            gone
        );
    }

    #[test]
    fn a_run_that_would_cross_the_slot_ceiling_is_refused_whole() {
        let shard = Store::named("shard.redb");
        write(shard.db(), |w| {
            w.open_table(ARENA_SLOT_CURSOR_TABLE)
                .expect("cursor")
                .insert(&(), &(MAX_SLOT_INDEX - 10))
                .expect("set cursor");
        });
        assert!(matches!(
            reserve(shard.db(), 1024),
            Err(ArenaSlotError::Exhausted)
        ));
        assert_eq!(
            cursor(shard.db()),
            Some(MAX_SLOT_INDEX - 10),
            "a refusal writes nothing"
        );
        assert_eq!(
            reserve(shard.db(), 10).expect("the last ten slots"),
            (MAX_SLOT_INDEX - 9, MAX_SLOT_INDEX)
        );
        assert!(matches!(
            reserve(shard.db(), 1),
            Err(ArenaSlotError::Exhausted)
        ));
    }

    #[test]
    fn a_slot_version_at_u32_max_is_exhausted_rather_than_wrapped() {
        let (_dir, db) = empty_store();
        let slot = 5u64;
        let last = write_raw(&db, |w| {
            let mut t = w.open_table(SLOT_VERSIONS_TABLE).expect("slot versions");
            retire_slot(&mut t, slot, u32::MAX - 1)
        })
        .expect("retire");
        assert_eq!(last, u32::MAX);
        let refused = write_raw(&db, |w| {
            let mut t = w.open_table(SLOT_VERSIONS_TABLE).expect("slot versions");
            retire_slot(&mut t, slot, u32::MAX)
        });
        assert!(matches!(
            refused,
            Err(SlotVersionError::Exhausted { slot_id: 5 })
        ));
        let rtxn = db.begin_read().expect("read txn");
        let t = rtxn.open_table(SLOT_VERSIONS_TABLE).expect("slot versions");
        assert_eq!(
            t.get(&slot).expect("row").map(|g| g.value()),
            Some(u32::MAX)
        );
    }
}
