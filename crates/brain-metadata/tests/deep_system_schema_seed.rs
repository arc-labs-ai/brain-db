//! The embedded `brain:` system schema: its seed on an empty store and its
//! reconciliation on every later open.
//!
//! Guarantees this file proves, each by reading the registry rows back after
//! the open rather than trusting the open's result:
//!
//! - A first open writes `brain` schema version 1, `brain:holds` as
//!   predicate 1, `brain:related_to` as relation type 1 and the two built-in
//!   extractors, and the rows depend only on the source and the time.
//! - Reopening over an identical seed changes no byte of any registry,
//!   schema-version or id high-water table.
//! - A system item the stored data lacks (an older build did not declare it)
//!   is interned on open under a fresh id above every id already handed out.
//! - A stored system item the seed no longer declares stays, with its id and
//!   row unchanged, so everything written against it keeps its meaning.
//! - A stored system item whose identity constraints differ from the seed
//!   (the 2026-12-23 `brain:holds` boot refusal) refuses the open with one
//!   typed error that names the item and its id, writes nothing, and refuses
//!   again on every reopen. Description, volatility and retention are not
//!   identity: they are re-stamped in place under the same id.
//! - A renamed system item is a new name: the old row keeps its id and name,
//!   the new name gets a fresh id.
//! - A user namespace's rows keep their ids and bytes across a reseed, and a
//!   system item backfilled after user uploads never takes a user id.
//!
//! An older build's data dir is simulated by editing the stored rows of a
//! seeded store; a later build's seed is simulated by applying the embedded
//! source plus one declaration at the active `brain` version, which is what
//! reconciliation does with the source it embeds.

use brain_core::{Cardinality, EntityTypeId, NamespaceId, PredicateId, StatementKind};
use brain_metadata::entity::types::{entity_type_intern, entity_type_lookup_rtxn};
use brain_metadata::extractor::ops::{extractor_list, extractor_lookup_by_qname};
use brain_metadata::relation::types::{
    relation_type_list, relation_type_lookup_by_qname, RelationTypeOpError,
};
use brain_metadata::schema::apply::{apply_schema_definitions, SchemaApplyError};
use brain_metadata::schema::predicate::{
    predicate_get, predicate_intern_with_subject, predicate_list, predicate_lookup_by_qname,
    PredicateOpError,
};
use brain_metadata::schema::store::{
    active_schema_ast, schema_active, schema_active_wtxn, schema_list, schema_upload,
    SchemaStoreError,
};
use brain_metadata::system_schema::{seed_system_schema_in, SYSTEM_SCHEMA_SOURCE};
use brain_metadata::tables::entity_type::{ENTITY_TYPES_BY_SCOPE_TABLE, ENTITY_TYPES_TABLE};
use brain_metadata::tables::extractor::{
    EXTRACTORS_BY_SCOPE_TABLE, EXTRACTORS_TABLE, EXTRACTOR_ID_HIGH_WATER_TABLE,
};
use brain_metadata::tables::predicate::{
    encode_kind_constraint, PredicateDefinition, SchemaOrigin, PREDICATES_BY_SCOPE_TABLE,
    PREDICATES_TABLE, PREDICATE_ID_HIGH_WATER_TABLE,
};
use brain_metadata::tables::relation_type::{
    RelationTypeDefinition, RELATION_TYPES_BY_SCOPE_TABLE, RELATION_TYPES_TABLE,
    RELATION_TYPE_ID_HIGH_WATER_TABLE,
};
use brain_metadata::tables::schema_version::{SCHEMA_ACTIVE_VERSIONS_TABLE, SCHEMA_VERSIONS_TABLE};
use brain_metadata::tables::scope::SPACE_BASE;
use brain_metadata::{DeclScope, MetadataDb, MetadataDbError, SystemSchemaError, TypeScope};
use brain_protocol::schema::{
    parse_schema, validate, validate_system_schema, SchemaItem, ValidatedSchema,
};
use redb::{ReadTransaction, ReadableDatabase, ReadableTable, TableHandle, WriteTransaction};
use std::path::{Path, PathBuf};

/// A named edit of one stored definition row.
type Edit<T> = (&'static str, fn(&mut T));

/// An entity type's scoped registry key: namespace id, space id, name.
type EntityTypeScopeKey = (u32, [u8; 16], String);

const T0: u64 = 1_700_000_000_000_000_000;
const BRAIN: &str = "brain";
const HOLDS: &str = "brain:holds";
const RELATED_TO: &str = "brain:related_to";

// ---------------------------------------------------------------------------
// Harness.
// ---------------------------------------------------------------------------

struct Store {
    _dir: tempfile::TempDir,
    path: PathBuf,
}

impl Store {
    /// A metadata file seeded by one `MetadataDb::open`, then closed.
    fn seeded() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("metadata.redb");
        drop(MetadataDb::open(&path).expect("first open seeds the system schema"));
        Self { _dir: dir, path }
    }

    fn open(&self) -> MetadataDb {
        MetadataDb::open(&self.path).expect("open over the stored system schema")
    }

    fn open_err(&self) -> MetadataDbError {
        match MetadataDb::open(&self.path) {
            Ok(_) => panic!("open must refuse the stored system schema"),
            Err(error) => error,
        }
    }

    /// Edit the closed store's rows, as an older build would have left them.
    fn edit(&self, f: impl FnOnce(&WriteTransaction)) {
        let db = MetadataDb::open(&self.path).expect("open before editing");
        let wtxn = db.write_txn().unwrap();
        f(&wtxn);
        wtxn.commit().unwrap();
    }

    /// Edit the rows without opening through `MetadataDb`, for a store whose
    /// open is refused.
    fn edit_raw(&self, f: impl FnOnce(&WriteTransaction)) {
        let db = redb::Database::create(&self.path).unwrap();
        let wtxn = db.begin_write().unwrap();
        f(&wtxn);
        wtxn.commit().unwrap();
    }

    /// Read the closed store without seeding or reconciling it.
    fn raw_read<T>(&self, f: impl FnOnce(&ReadTransaction) -> T) -> T {
        let db = redb::Database::create(&self.path).unwrap();
        let rtxn = db.begin_read().unwrap();
        f(&rtxn)
    }

    fn snapshot(&self) -> Snapshot {
        self.raw_read(Snapshot::read)
    }
}

/// Every row the seed and its reconciliation can write.
#[derive(Debug, PartialEq)]
struct Snapshot {
    predicates: Vec<(u32, PredicateDefinition)>,
    predicates_by_scope: Vec<(([u8; 16], String), u32)>,
    predicate_high_water: Option<u32>,
    relation_types: Vec<(u32, RelationTypeDefinition)>,
    relation_types_by_scope: Vec<(([u8; 16], String), u32)>,
    relation_type_high_water: Option<u32>,
    extractors: Vec<String>,
    extractors_by_scope: Vec<(([u8; 16], String), u32)>,
    extractor_high_water: Option<u32>,
    entity_types: Vec<String>,
    entity_types_by_scope: Vec<(EntityTypeScopeKey, u32)>,
    schema_versions: Vec<String>,
    schema_active: Vec<((String, [u8; 16]), u32)>,
}

impl Snapshot {
    fn read(rtxn: &ReadTransaction) -> Self {
        fn scoped(
            rtxn: &ReadTransaction,
            def: redb::TableDefinition<'static, ([u8; 16], &'static str), u32>,
        ) -> Vec<(([u8; 16], String), u32)> {
            let t = rtxn.open_table(def).unwrap();
            t.iter()
                .unwrap()
                .map(|e| {
                    let (k, v) = e.unwrap();
                    let (space, qname) = k.value();
                    ((space, qname.to_string()), v.value())
                })
                .collect()
        }
        let predicates = {
            let t = rtxn.open_table(PREDICATES_TABLE).unwrap();
            t.iter()
                .unwrap()
                .map(|e| {
                    let (k, v) = e.unwrap();
                    (k.value(), v.value())
                })
                .collect()
        };
        let relation_types = {
            let t = rtxn.open_table(RELATION_TYPES_TABLE).unwrap();
            t.iter()
                .unwrap()
                .map(|e| {
                    let (k, v) = e.unwrap();
                    (k.value(), v.value())
                })
                .collect()
        };
        let extractors = {
            let t = rtxn.open_table(EXTRACTORS_TABLE).unwrap();
            t.iter()
                .unwrap()
                .map(|e| format!("{:?}", e.unwrap().1.value()))
                .collect()
        };
        let entity_types = {
            let t = rtxn.open_table(ENTITY_TYPES_TABLE).unwrap();
            t.iter()
                .unwrap()
                .map(|e| format!("{:?}", e.unwrap().1.value()))
                .collect()
        };
        let entity_types_by_scope = {
            let t = rtxn.open_table(ENTITY_TYPES_BY_SCOPE_TABLE).unwrap();
            t.iter()
                .unwrap()
                .map(|e| {
                    let (k, v) = e.unwrap();
                    let (ns, space, name) = k.value();
                    ((ns, space, name.to_string()), v.value())
                })
                .collect()
        };
        let schema_versions = {
            let t = rtxn.open_table(SCHEMA_VERSIONS_TABLE).unwrap();
            t.iter()
                .unwrap()
                .map(|e| format!("{:?}", e.unwrap().1.value()))
                .collect()
        };
        let schema_active = {
            let t = rtxn.open_table(SCHEMA_ACTIVE_VERSIONS_TABLE).unwrap();
            t.iter()
                .unwrap()
                .map(|e| {
                    let (k, v) = e.unwrap();
                    let (ns, space) = k.value();
                    ((ns.to_string(), space), v.value())
                })
                .collect()
        };
        let high_water = |def: redb::TableDefinition<'static, (), u32>| {
            rtxn.open_table(def)
                .unwrap()
                .get(&())
                .unwrap()
                .map(|g| g.value())
        };
        Self {
            predicates,
            predicates_by_scope: scoped(rtxn, PREDICATES_BY_SCOPE_TABLE),
            predicate_high_water: high_water(PREDICATE_ID_HIGH_WATER_TABLE),
            relation_types,
            relation_types_by_scope: scoped(rtxn, RELATION_TYPES_BY_SCOPE_TABLE),
            relation_type_high_water: high_water(RELATION_TYPE_ID_HIGH_WATER_TABLE),
            extractors,
            extractors_by_scope: scoped(rtxn, EXTRACTORS_BY_SCOPE_TABLE),
            extractor_high_water: high_water(EXTRACTOR_ID_HIGH_WATER_TABLE),
            entity_types,
            entity_types_by_scope,
            schema_versions,
            schema_active,
        }
    }

    fn predicate(&self, id: u32) -> &PredicateDefinition {
        &self
            .predicates
            .iter()
            .find(|(k, _)| *k == id)
            .unwrap_or_else(|| panic!("predicate {id} present"))
            .1
    }

    fn predicates_in(&self, namespace: &str) -> Vec<(u32, PredicateDefinition)> {
        self.predicates
            .iter()
            .filter(|(_, row)| row.namespace == namespace)
            .cloned()
            .collect()
    }

    fn relation_types_in(&self, namespace: &str) -> Vec<(u32, RelationTypeDefinition)> {
        self.relation_types
            .iter()
            .filter(|(_, row)| row.namespace == namespace)
            .cloned()
            .collect()
    }
}

fn holds_id(rtxn: &ReadTransaction) -> Option<u32> {
    rtxn.open_table(PREDICATES_BY_SCOPE_TABLE)
        .unwrap()
        .get(&(SPACE_BASE, HOLDS))
        .unwrap()
        .map(|g| g.value())
}

fn related_to_id(rtxn: &ReadTransaction) -> Option<u32> {
    rtxn.open_table(RELATION_TYPES_BY_SCOPE_TABLE)
        .unwrap()
        .get(&(SPACE_BASE, RELATED_TO))
        .unwrap()
        .map(|g| g.value())
}

fn rewrite_predicate(wtxn: &WriteTransaction, id: u32, f: impl FnOnce(&mut PredicateDefinition)) {
    let mut t = wtxn.open_table(PREDICATES_TABLE).unwrap();
    let mut row = t.get(&id).unwrap().expect("predicate row").value();
    f(&mut row);
    t.insert(&id, &row).unwrap();
}

fn rewrite_relation_type(
    wtxn: &WriteTransaction,
    id: u32,
    f: impl FnOnce(&mut RelationTypeDefinition),
) {
    let mut t = wtxn.open_table(RELATION_TYPES_TABLE).unwrap();
    let mut row = t.get(&id).unwrap().expect("relation type row").value();
    f(&mut row);
    t.insert(&id, &row).unwrap();
}

/// Remove a predicate's row and its name, leaving the id high-water mark.
fn remove_predicate(wtxn: &WriteTransaction, qname: &str) -> u32 {
    let id = wtxn
        .open_table(PREDICATES_BY_SCOPE_TABLE)
        .unwrap()
        .remove(&(SPACE_BASE, qname))
        .unwrap()
        .expect("named predicate")
        .value();
    wtxn.open_table(PREDICATES_TABLE)
        .unwrap()
        .remove(&id)
        .unwrap()
        .expect("predicate row");
    id
}

/// Remove a relation type's row and its name, leaving the id high-water mark.
fn remove_relation_type(wtxn: &WriteTransaction, qname: &str) -> u32 {
    let id = wtxn
        .open_table(RELATION_TYPES_BY_SCOPE_TABLE)
        .unwrap()
        .remove(&(SPACE_BASE, qname))
        .unwrap()
        .expect("named relation type")
        .value();
    wtxn.open_table(RELATION_TYPES_TABLE)
        .unwrap()
        .remove(&id)
        .unwrap()
        .expect("relation type row");
    id
}

/// Rename a stored predicate in place: same id, row and constraints.
fn rename_predicate(wtxn: &WriteTransaction, from: &str, to_name: &str) -> u32 {
    let id = {
        let mut idx = wtxn.open_table(PREDICATES_BY_SCOPE_TABLE).unwrap();
        let id = idx
            .remove(&(SPACE_BASE, from))
            .unwrap()
            .expect("named predicate")
            .value();
        idx.insert(&(SPACE_BASE, format!("{BRAIN}:{to_name}").as_str()), &id)
            .unwrap();
        id
    };
    rewrite_predicate(wtxn, id, |row| row.name = to_name.to_string());
    id
}

fn rename_relation_type(wtxn: &WriteTransaction, from: &str, to_name: &str) -> u32 {
    let id = {
        let mut idx = wtxn.open_table(RELATION_TYPES_BY_SCOPE_TABLE).unwrap();
        let id = idx
            .remove(&(SPACE_BASE, from))
            .unwrap()
            .expect("named relation type")
            .value();
        idx.insert(&(SPACE_BASE, format!("{BRAIN}:{to_name}").as_str()), &id)
            .unwrap();
        id
    };
    rewrite_relation_type(wtxn, id, |row| row.name = to_name.to_string());
    id
}

/// The embedded system source with `extra` declarations appended: the seed a
/// later build would embed.
fn later_seed(extra: &str) -> ValidatedSchema {
    let source = format!("{SYSTEM_SCHEMA_SOURCE}\n{extra}\n");
    validate_system_schema(&parse_schema(&source).expect("later seed parses"))
        .expect("later seed validates in system mode")
}

/// Reconcile a store against `seed` exactly as an open reconciles it against
/// the embedded source: the registry projections at the active `brain`
/// version, in the system namespace's base scope.
fn reconcile_with(db: &MetadataDb, seed: &ValidatedSchema) -> Result<(), SchemaApplyError> {
    let wtxn = db.write_txn().unwrap();
    let version = schema_active_wtxn(&wtxn, DeclScope::base(BRAIN))
        .unwrap()
        .expect("brain schema active");
    apply_schema_definitions(&wtxn, seed, SPACE_BASE, version, T0)?;
    wtxn.commit().unwrap();
    Ok(())
}

fn upload_user(db: &MetadataDb, src: &str) -> u32 {
    let validated = validate(&parse_schema(src).expect("parse")).expect("validate");
    let wtxn = db.write_txn().unwrap();
    let version = schema_upload(&wtxn, &validated, SPACE_BASE, T0).expect("user upload");
    wtxn.commit().unwrap();
    version
}

const ACME: &str = "namespace acme
define entity_type Person { attributes {} }
define predicate prefers { kind: Preference object: Value<text> }
define predicate holds { kind: Preference object: Value<text> }
define relation_type reports_to { from: Any to: Any cardinality: many-to-one }
";

fn assert_predicate_conflict(err: &MetadataDbError, qname: &str, id: u32) {
    match err {
        MetadataDbError::SystemSchemaSeed(SystemSchemaError::Incompatible {
            item, field, ..
        }) => {
            assert_eq!(item.qname(), qname, "differing field: {field}");
            assert_eq!(item.id(), id, "differing field: {field}");
        }
        other => panic!("expected a predicate conflict on {qname}, got {other:?}"),
    }
}

fn assert_relation_type_conflict(err: &MetadataDbError, qname: &str, id: u32) {
    match err {
        MetadataDbError::SystemSchemaSeed(SystemSchemaError::Incompatible {
            item, field, ..
        }) => {
            assert_eq!(item.qname(), qname, "differing field: {field}");
            assert_eq!(item.id(), id, "differing field: {field}");
        }
        other => panic!("expected a relation-type conflict on {qname}, got {other:?}"),
    }
}

fn path_of(store: &Store) -> &Path {
    &store.path
}

// ---------------------------------------------------------------------------
// Seed on an empty store.
// ---------------------------------------------------------------------------

mod empty_store {
    use super::*;

    #[test]
    fn a_first_open_seeds_brain_v1_with_holds_as_predicate_one_and_related_to_as_relation_type_one()
    {
        let store = Store::seeded();
        let db = store.open();
        let rtxn = db.read_txn().unwrap();

        assert_eq!(
            schema_active(&rtxn, DeclScope::base(BRAIN)).unwrap(),
            Some(1)
        );

        let predicates = predicate_list(&rtxn, Some(BRAIN)).unwrap();
        assert_eq!(predicates.len(), 1, "the seed declares one predicate");
        let holds = &predicates[0];
        assert_eq!(holds.canonical(), HOLDS);
        assert_eq!(holds.id, PredicateId(1));
        assert_eq!(holds.kind_constraint, Some(StatementKind::Fact));
        assert_eq!(holds.object_type_constraint_byte, 0, "object: Any");
        assert_eq!(holds.object_entity_type_id, 0);
        assert_eq!(holds.subject_entity_type_id, 0);
        assert!(!holds.is_stateful);
        assert!(!holds.volatile);
        assert_eq!(holds.schema_version, 1);

        let relation_types = relation_type_list(&rtxn, Some(BRAIN)).unwrap();
        assert_eq!(
            relation_types.len(),
            1,
            "the seed declares one relation type"
        );
        let related_to = &relation_types[0];
        assert_eq!(related_to.canonical(), RELATED_TO);
        assert_eq!(related_to.id.raw(), 1);
        assert_eq!(related_to.cardinality, Cardinality::ManyToMany);
        assert!(related_to.is_symmetric);
        assert_eq!((related_to.from_type, related_to.to_type), (None, None));
    }

    #[test]
    fn a_first_open_leaves_every_id_high_water_mark_at_the_last_system_id() {
        let store = Store::seeded();
        let snap = store.snapshot();
        assert_eq!(snap.predicate_high_water, Some(1));
        assert_eq!(snap.relation_type_high_water, Some(1));
        assert_eq!(snap.predicates.len(), 1);
        assert_eq!(snap.relation_types.len(), 1);
        assert_eq!(snap.extractors.len(), 2);
        assert!(
            snap.entity_types.is_empty(),
            "the seed declares no entity type"
        );
        assert!(
            snap.predicate(1).origin().is_schema_declared(),
            "a seeded predicate is schema-declared, never an implicit write"
        );
        assert_eq!(
            snap.predicate(1).origin(),
            SchemaOrigin::SchemaDeclared { version: 1 }
        );
    }

    #[test]
    fn the_seed_writes_the_same_rows_for_the_same_time() {
        let seed_at = |dir: &tempfile::TempDir| {
            let path = dir.path().join("metadata.redb");
            let db = redb::Database::create(&path).unwrap();
            let wtxn = db.begin_write().unwrap();
            brain_metadata::tables::materialize_all_tables(&wtxn).unwrap();
            seed_system_schema_in(&wtxn, T0).unwrap();
            wtxn.commit().unwrap();
            let rtxn = db.begin_read().unwrap();
            Snapshot::read(&rtxn)
        };
        let (a, b) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        assert_eq!(seed_at(&a), seed_at(&b));
    }
}

// ---------------------------------------------------------------------------
// Reopen with an identical seed.
// ---------------------------------------------------------------------------

mod identical_reseed {
    use super::*;

    #[test]
    fn reopening_with_the_identical_seed_changes_no_registry_or_schema_byte() {
        let store = Store::seeded();
        let before = store.snapshot();
        for _ in 0..3 {
            drop(store.open());
            assert_eq!(store.snapshot(), before, "a reopen rewrote a seeded row");
        }
    }

    #[test]
    fn reseeding_at_a_fixed_time_inside_the_callers_transaction_is_a_no_op() {
        let store = Store::seeded();
        let before = store.snapshot();
        store.edit_raw(|wtxn| {
            seed_system_schema_in(wtxn, T0).unwrap();
            seed_system_schema_in(wtxn, T0 + 1).unwrap();
        });
        assert_eq!(store.snapshot(), before);
    }

    #[test]
    fn a_reopen_never_adds_a_brain_schema_version() {
        let store = Store::seeded();
        drop(store.open());
        let db = store.open();
        let rtxn = db.read_txn().unwrap();
        let versions = schema_list(&rtxn, DeclScope::base(BRAIN)).unwrap();
        assert_eq!(
            versions.iter().map(|v| v.version).collect::<Vec<_>>(),
            [1],
            "reconciliation works at the active version"
        );
    }
}

// ---------------------------------------------------------------------------
// The seed declares an item the stored data lacks.
// ---------------------------------------------------------------------------

mod seed_adds {
    use super::*;

    #[test]
    fn a_system_predicate_an_older_store_lacks_is_interned_on_open_under_a_fresh_id() {
        let store = Store::seeded();
        store.edit(|wtxn| {
            assert_eq!(remove_predicate(wtxn, HOLDS), 1);
        });
        drop(store.open());

        let snap = store.snapshot();
        let id = store
            .raw_read(holds_id)
            .expect("brain:holds interned on open");
        assert_eq!(id, 2, "a retired id is never handed out again");
        assert_eq!(snap.predicate_high_water, Some(2));
        let row = snap.predicate(id);
        assert_eq!(
            row.kind_constraint,
            encode_kind_constraint(Some(StatementKind::Fact))
        );
        assert_eq!(row.origin(), SchemaOrigin::SchemaDeclared { version: 1 });
        assert!(snap.predicates.iter().all(|(k, _)| *k != 1));
    }

    #[test]
    fn a_system_relation_type_an_older_store_lacks_is_interned_on_open_under_a_fresh_id() {
        let store = Store::seeded();
        store.edit(|wtxn| {
            assert_eq!(remove_relation_type(wtxn, RELATED_TO), 1);
        });
        drop(store.open());

        let snap = store.snapshot();
        let id = store
            .raw_read(related_to_id)
            .expect("brain:related_to interned on open");
        assert_eq!(id, 2, "a retired id is never handed out again");
        assert_eq!(snap.relation_type_high_water, Some(2));
        let db = store.open();
        let rtxn = db.read_txn().unwrap();
        let got = relation_type_lookup_by_qname(&rtxn, DeclScope::base(BRAIN), "related_to")
            .unwrap()
            .unwrap();
        assert_eq!(got.cardinality, Cardinality::ManyToMany);
        assert!(got.is_symmetric);
    }

    #[test]
    fn a_later_seed_adding_a_predicate_and_an_entity_type_keeps_every_existing_system_id() {
        let store = Store::seeded();
        let before = store.snapshot();
        let db = store.open();
        let seed = later_seed(
            "define entity_type Device { attributes {} }\n\
             define predicate operates { kind: Fact object: Any }",
        );
        reconcile_with(&db, &seed).expect("an additive seed reconciles");
        drop(db);

        let after = store.snapshot();
        assert_eq!(
            after.predicate(1),
            before.predicate(1),
            "brain:holds unchanged"
        );
        assert_eq!(
            after.relation_types_in(BRAIN),
            before.relation_types_in(BRAIN)
        );
        assert_eq!(after.extractors, before.extractors);

        let db = store.open();
        let rtxn = db.read_txn().unwrap();
        let operates = predicate_lookup_by_qname(&rtxn, DeclScope::base(BRAIN), "operates")
            .unwrap()
            .expect("brain:operates interned");
        assert_eq!(operates.id, PredicateId(2));
        let device =
            entity_type_lookup_rtxn(&rtxn, TypeScope::base(NamespaceId::SYSTEM.raw()), "Device")
                .unwrap()
                .expect("brain:Device interned in the system namespace");
        assert_eq!(device.namespace_id, NamespaceId::SYSTEM.raw());
    }
}

// ---------------------------------------------------------------------------
// The stored data holds an item the seed no longer declares.
// ---------------------------------------------------------------------------

mod seed_removes {
    use super::*;

    #[test]
    fn a_stored_system_predicate_the_seed_no_longer_declares_keeps_its_id_and_row() {
        let store = Store::seeded();
        let mut owns_id = 0;
        store.edit(|wtxn| {
            owns_id = predicate_intern_with_subject(
                wtxn,
                DeclScope::base(BRAIN),
                "owns",
                Some(StatementKind::Attribute),
                2u8,
                0,
                1,
                "An older build's possession predicate.",
                true,
                T0,
            )
            .unwrap()
            .raw();
        });
        let before = store.snapshot();
        drop(store.open());
        let after = store.snapshot();

        assert_eq!(owns_id, 2);
        assert_eq!(after.predicate(owns_id), before.predicate(owns_id));
        assert_eq!(after, before, "open neither removes nor rewrites it");
        let db = store.open();
        let rtxn = db.read_txn().unwrap();
        let owns = predicate_get(&rtxn, PredicateId(owns_id)).unwrap().unwrap();
        assert_eq!(owns.canonical(), "brain:owns");
    }

    #[test]
    fn a_stored_system_relation_type_the_seed_no_longer_declares_keeps_its_id_and_row() {
        let store = Store::seeded();
        store.edit(|wtxn| {
            brain_metadata::relation::types::relation_type_intern(
                wtxn,
                DeclScope::base(BRAIN),
                "family_of",
                None,
                None,
                Cardinality::ManyToMany,
                true,
                1,
                "An older build's kinship relation.",
                T0,
            )
            .unwrap();
        });
        let before = store.snapshot();
        drop(store.open());
        assert_eq!(store.snapshot(), before);

        let db = store.open();
        let rtxn = db.read_txn().unwrap();
        let got = relation_type_lookup_by_qname(&rtxn, DeclScope::base(BRAIN), "family_of")
            .unwrap()
            .expect("brain:family_of still resolves");
        assert_eq!(got.id.raw(), 2);
    }

    #[test]
    fn a_stored_system_entity_type_the_seed_never_declared_keeps_its_id_and_row() {
        let store = Store::seeded();
        let mut id = EntityTypeId(0);
        store.edit(|wtxn| {
            id = entity_type_intern(
                wtxn,
                TypeScope::base(NamespaceId::SYSTEM.raw()),
                "Legacy",
                Vec::new(),
                T0,
            )
            .unwrap();
        });
        let before = store.snapshot();
        drop(store.open());
        assert_eq!(store.snapshot(), before);

        let db = store.open();
        let rtxn = db.read_txn().unwrap();
        let got =
            entity_type_lookup_rtxn(&rtxn, TypeScope::base(NamespaceId::SYSTEM.raw()), "Legacy")
                .unwrap()
                .expect("brain:Legacy still resolves");
        assert_eq!(got.id(), id);
    }
}

// ---------------------------------------------------------------------------
// The stored data and the seed disagree on an item's constraints.
// ---------------------------------------------------------------------------

mod constraints_change {
    use super::*;

    /// A differing `brain:holds` kind refuses open with
    /// `SystemSchemaError::Incompatible { field: "kind" }`.
    #[test]
    fn an_older_holds_kind_refuses_open_with_incompatible_kind() {
        let store = Store::seeded();
        store.edit(|wtxn| {
            rewrite_predicate(wtxn, 1, |row| {
                row.kind_constraint = encode_kind_constraint(Some(StatementKind::Attribute));
            });
        });

        let err = store.open_err();
        assert_predicate_conflict(&err, HOLDS, 1);
        let MetadataDbError::SystemSchemaSeed(SystemSchemaError::Incompatible { field, .. }) = &err
        else {
            panic!("expected an incompatible system vocabulary, got {err:?}");
        };
        assert_eq!(*field, "kind");
        assert_eq!(
            err.to_string(),
            "system schema seed: brain:holds (id 1): field kind is Attribute in storage and \
             Fact in the embedded seed; the data dir was written by an incompatible build"
        );
    }

    #[test]
    fn a_dangling_predicate_scope_index_refuses_open_with_storage_corruption() {
        let store = Store::seeded();
        store.edit(|wtxn| {
            let index = wtxn.open_table(PREDICATES_BY_SCOPE_TABLE).unwrap();
            let id = index.get(&(SPACE_BASE, HOLDS)).unwrap().unwrap().value();
            let mut rows = wtxn.open_table(PREDICATES_TABLE).unwrap();
            assert!(rows.remove(&id).unwrap().is_some());
        });

        let err = store.open_err();
        let MetadataDbError::SystemSchemaSeed(SystemSchemaError::Storage(
            redb::StorageError::Corrupted(detail),
        )) = err
        else {
            panic!("expected storage corruption, got {err:?}");
        };
        assert_eq!(
            detail,
            format!(
                "{} key ({SPACE_BASE:?}, {HOLDS:?}) points to missing {} key 1",
                PREDICATES_BY_SCOPE_TABLE.name(),
                PREDICATES_TABLE.name(),
            )
        );
    }

    #[test]
    fn a_dangling_relation_type_scope_index_refuses_open_with_storage_corruption() {
        let store = Store::seeded();
        store.edit(|wtxn| {
            let index = wtxn.open_table(RELATION_TYPES_BY_SCOPE_TABLE).unwrap();
            let id = index
                .get(&(SPACE_BASE, RELATED_TO))
                .unwrap()
                .unwrap()
                .value();
            let mut rows = wtxn.open_table(RELATION_TYPES_TABLE).unwrap();
            assert!(rows.remove(&id).unwrap().is_some());
        });

        let err = store.open_err();
        let MetadataDbError::SystemSchemaSeed(SystemSchemaError::Storage(
            redb::StorageError::Corrupted(detail),
        )) = err
        else {
            panic!("expected storage corruption, got {err:?}");
        };
        assert_eq!(
            detail,
            format!(
                "{} key ({SPACE_BASE:?}, {RELATED_TO:?}) points to missing {} key 1",
                RELATION_TYPES_BY_SCOPE_TABLE.name(),
                RELATION_TYPES_TABLE.name(),
            )
        );
    }

    #[test]
    fn every_identity_constraint_of_a_system_predicate_refuses_open_when_it_differs() {
        let edits: [Edit<PredicateDefinition>; 5] = [
            ("kind", |row| {
                row.kind_constraint = encode_kind_constraint(Some(StatementKind::Event));
            }),
            ("object variant", |row| row.object_type_constraint_byte = 2),
            ("object entity type", |row| {
                row.object_type_constraint_byte = 1;
                row.object_entity_type_id = 9;
            }),
            ("subject entity type", |row| row.subject_entity_type_id = 9),
            ("stateful", |row| row.is_stateful = !row.is_stateful),
        ];
        for (what, edit) in edits {
            let store = Store::seeded();
            store.edit(|wtxn| rewrite_predicate(wtxn, 1, edit));
            let err = MetadataDb::open(path_of(&store))
                .err()
                .unwrap_or_else(|| panic!("a differing {what} must refuse the open"));
            assert_predicate_conflict(&err, HOLDS, 1);
        }
    }

    #[test]
    fn every_identity_constraint_of_a_system_relation_type_refuses_open_when_it_differs() {
        let edits: [Edit<RelationTypeDefinition>; 4] = [
            ("cardinality", |row| {
                row.cardinality = Cardinality::OneToMany.as_u8();
            }),
            ("symmetry", |row| row.is_symmetric = 0),
            ("from type", |row| row.from_entity_type_id = 9),
            ("to type", |row| row.to_entity_type_id = 9),
        ];
        for (what, edit) in edits {
            let store = Store::seeded();
            store.edit(|wtxn| rewrite_relation_type(wtxn, 1, edit));
            let err = MetadataDb::open(path_of(&store))
                .err()
                .unwrap_or_else(|| panic!("a differing {what} must refuse the open"));
            assert_relation_type_conflict(&err, RELATED_TO, 1);
        }
    }

    #[test]
    fn a_refused_reconciliation_writes_nothing_and_refuses_again_on_every_reopen() {
        let store = Store::seeded();
        store.edit(|wtxn| {
            rewrite_predicate(wtxn, 1, |row| {
                row.kind_constraint = encode_kind_constraint(Some(StatementKind::Attribute));
            });
            // Reconciliation restores a missing built-in extractor before it
            // reaches the predicates; a refusal must undo that too.
            let id = wtxn
                .open_table(EXTRACTORS_BY_SCOPE_TABLE)
                .unwrap()
                .remove(&(SPACE_BASE, "brain:classifier"))
                .unwrap()
                .unwrap()
                .value();
            wtxn.open_table(EXTRACTORS_TABLE)
                .unwrap()
                .remove(&id)
                .unwrap()
                .unwrap();
        });
        let before = store.snapshot();

        for _ in 0..2 {
            assert_predicate_conflict(&store.open_err(), HOLDS, 1);
            assert_eq!(store.snapshot(), before, "a refused open wrote a row");
        }
        let classifier = store.raw_read(|rtxn| {
            extractor_lookup_by_qname(rtxn, DeclScope::base(BRAIN), "classifier").unwrap()
        });
        assert!(
            classifier.is_none(),
            "the refused open left the extractor unrestored"
        );
    }

    #[test]
    fn a_relation_type_conflict_is_reported_before_a_predicate_conflict_in_declaration_order() {
        let store = Store::seeded();
        store.edit(|wtxn| {
            rewrite_predicate(wtxn, 1, |row| row.is_stateful = true);
            rewrite_relation_type(wtxn, 1, |row| row.is_symmetric = 0);
        });
        assert_relation_type_conflict(&store.open_err(), RELATED_TO, 1);
    }

    #[test]
    fn a_description_difference_is_restamped_in_place_under_the_same_id() {
        let store = Store::seeded();
        let seeded = store.snapshot().predicate(1).clone();
        store.edit(|wtxn| {
            rewrite_predicate(wtxn, 1, |row| row.description = "an older wording".into());
        });
        drop(store.open());

        let snap = store.snapshot();
        let row = snap.predicate(1);
        assert_eq!(row.description, seeded.description);
        assert_eq!(row.kind_constraint, seeded.kind_constraint);
        assert_eq!(row.origin(), seeded.origin());
        assert_eq!(store.raw_read(holds_id), Some(1));
        assert_eq!(snap.predicate_high_water, Some(1), "no id was allocated");
    }

    #[test]
    fn volatility_and_retention_differences_are_overwritten_on_open_under_the_same_id() {
        let store = Store::seeded();
        store.edit(|wtxn| {
            rewrite_predicate(wtxn, 1, |row| {
                row.is_volatile = true;
                row.retention_seconds = 60;
            });
        });
        drop(store.open());

        let snap = store.snapshot();
        let row = snap.predicate(1);
        assert!(!row.is_volatile, "the seed declares volatile: false");
        assert_eq!(row.retention_seconds, 0, "the seed declares no retention");
        assert_eq!(store.raw_read(holds_id), Some(1));
    }

    #[test]
    fn an_implicit_brain_holds_row_with_other_constraints_is_adopted_in_place() {
        let store = Store::seeded();
        store.edit(|wtxn| {
            rewrite_predicate(wtxn, 1, |row| {
                let origin = SchemaOrigin::ImplicitFromWrite { first_seen_lsn: 7 };
                row.origin_tag = origin.tag();
                row.origin_payload = origin.payload();
                row.schema_version = 0;
                row.kind_constraint = encode_kind_constraint(Some(StatementKind::Attribute));
            });
        });
        drop(store.open());

        let snap = store.snapshot();
        let row = snap.predicate(1);
        assert_eq!(row.origin(), SchemaOrigin::SchemaDeclared { version: 1 });
        assert_eq!(
            row.kind_constraint,
            encode_kind_constraint(Some(StatementKind::Fact))
        );
        assert_eq!(store.raw_read(holds_id), Some(1));
    }

    /// A refusal over stored system vocabulary must say what is incompatible,
    /// so an operator can tell an incompatible data dir from a user schema
    /// conflict without reading the source.
    #[test]
    fn a_system_vocabulary_refusal_names_the_differing_field_and_both_values() {
        let store = Store::seeded();
        store.edit(|wtxn| {
            rewrite_predicate(wtxn, 1, |row| {
                row.kind_constraint = encode_kind_constraint(Some(StatementKind::Attribute));
            });
        });
        let message = store.open_err().to_string();
        assert!(message.contains("brain:holds"), "{message}");
        assert!(
            message.contains("kind"),
            "names the differing field: {message}"
        );
        assert!(
            message.contains("Attribute"),
            "names the stored value: {message}"
        );
        assert!(
            message.contains("Fact"),
            "names the embedded value: {message}"
        );
    }

    #[test]
    fn a_later_seed_changing_a_stored_predicate_kind_is_refused_by_the_same_typed_conflict() {
        let store = Store::seeded();
        let before = store.snapshot();
        let db = store.open();
        // A later build's seed that re-kinds a predicate the store already has.
        store_owns(&db, Some(StatementKind::Fact));
        let seed = later_seed("define predicate owns { kind: Preference object: Value<text> }");
        let snapshot_before = Snapshot::read(&db.read_txn().unwrap());
        match reconcile_with(&db, &seed) {
            Err(SchemaApplyError::Predicate(PredicateOpError::AlreadyExists {
                qname,
                existing_id,
            })) => {
                assert_eq!(qname, "brain:owns");
                assert_eq!(existing_id, PredicateId(2));
            }
            other => panic!("expected a conflict on brain:owns, got {other:?}"),
        }
        assert_eq!(Snapshot::read(&db.read_txn().unwrap()), snapshot_before);
        assert_eq!(snapshot_before.predicate(1), before.predicate(1));
    }

    fn store_owns(db: &MetadataDb, kind: Option<StatementKind>) {
        let wtxn = db.write_txn().unwrap();
        predicate_intern_with_subject(
            &wtxn,
            DeclScope::base(BRAIN),
            "owns",
            kind,
            2u8,
            0,
            1,
            "",
            false,
            T0,
        )
        .unwrap();
        wtxn.commit().unwrap();
    }
}

// ---------------------------------------------------------------------------
// The seed renames an item the stored data holds.
// ---------------------------------------------------------------------------

mod seed_renames {
    use super::*;

    #[test]
    fn a_renamed_system_predicate_keeps_the_old_name_on_the_old_id_and_interns_the_new_name_fresh()
    {
        let store = Store::seeded();
        store.edit(|wtxn| {
            assert_eq!(rename_predicate(wtxn, HOLDS, "possesses"), 1);
        });
        drop(store.open());

        let db = store.open();
        let rtxn = db.read_txn().unwrap();
        let old = predicate_get(&rtxn, PredicateId(1)).unwrap().unwrap();
        assert_eq!(old.canonical(), "brain:possesses", "id 1 keeps its meaning");
        let holds = predicate_lookup_by_qname(&rtxn, DeclScope::base(BRAIN), "holds")
            .unwrap()
            .expect("brain:holds interned");
        assert_eq!(holds.id, PredicateId(2));
        assert_eq!(holds.kind_constraint, old.kind_constraint);
        assert_eq!(predicate_list(&rtxn, Some(BRAIN)).unwrap().len(), 2);
    }

    #[test]
    fn a_renamed_system_relation_type_keeps_the_old_name_on_the_old_id_and_interns_the_new_name_fresh(
    ) {
        let store = Store::seeded();
        store.edit(|wtxn| {
            assert_eq!(rename_relation_type(wtxn, RELATED_TO, "linked_to"), 1);
        });
        drop(store.open());

        let db = store.open();
        let rtxn = db.read_txn().unwrap();
        let old = relation_type_lookup_by_qname(&rtxn, DeclScope::base(BRAIN), "linked_to")
            .unwrap()
            .expect("brain:linked_to still resolves");
        assert_eq!(old.id.raw(), 1);
        let new = relation_type_lookup_by_qname(&rtxn, DeclScope::base(BRAIN), "related_to")
            .unwrap()
            .expect("brain:related_to interned");
        assert_eq!(new.id.raw(), 2);
    }
}

// ---------------------------------------------------------------------------
// User-schema rows across a reseed.
// ---------------------------------------------------------------------------

mod user_schema {
    use super::*;

    fn reupload_acme(store: &Store) -> Result<u32, SchemaStoreError> {
        let db = store.open();
        let validated = validate(&parse_schema(ACME).unwrap()).unwrap();
        let wtxn = db.write_txn().unwrap();
        schema_upload(&wtxn, &validated, SPACE_BASE, T0)
    }

    #[test]
    fn a_dangling_user_relation_type_scope_index_refuses_upload_with_storage_corruption() {
        const QNAME: &str = "acme:reports_to";
        let store = Store::seeded();
        upload_user(&store.open(), ACME);
        let mut id = 0;
        store.edit(|wtxn| {
            let index = wtxn.open_table(RELATION_TYPES_BY_SCOPE_TABLE).unwrap();
            id = index.get(&(SPACE_BASE, QNAME)).unwrap().unwrap().value();
            let mut rows = wtxn.open_table(RELATION_TYPES_TABLE).unwrap();
            assert!(rows.remove(&id).unwrap().is_some());
        });

        let err = reupload_acme(&store).unwrap_err();
        let SchemaStoreError::Apply(SchemaApplyError::RelationType(RelationTypeOpError::Storage(
            redb::StorageError::Corrupted(detail),
        ))) = err
        else {
            panic!("expected relation-type storage corruption, got {err:?}");
        };
        assert_eq!(
            detail,
            format!(
                "{} key ({SPACE_BASE:?}, {QNAME:?}) points to missing {} key {id}",
                RELATION_TYPES_BY_SCOPE_TABLE.name(),
                RELATION_TYPES_TABLE.name(),
            )
        );
    }

    #[test]
    fn a_dangling_user_predicate_scope_index_refuses_upload_with_storage_corruption() {
        const QNAME: &str = "acme:prefers";
        let store = Store::seeded();
        upload_user(&store.open(), ACME);
        let mut id = 0;
        store.edit(|wtxn| {
            let index = wtxn.open_table(PREDICATES_BY_SCOPE_TABLE).unwrap();
            id = index.get(&(SPACE_BASE, QNAME)).unwrap().unwrap().value();
            let mut rows = wtxn.open_table(PREDICATES_TABLE).unwrap();
            assert!(rows.remove(&id).unwrap().is_some());
        });

        let err = reupload_acme(&store).unwrap_err();
        let SchemaStoreError::Apply(SchemaApplyError::Predicate(PredicateOpError::Storage(
            redb::StorageError::Corrupted(detail),
        ))) = err
        else {
            panic!("expected predicate storage corruption, got {err:?}");
        };
        assert_eq!(
            detail,
            format!(
                "{} key ({SPACE_BASE:?}, {QNAME:?}) points to missing {} key {id}",
                PREDICATES_BY_SCOPE_TABLE.name(),
                PREDICATES_TABLE.name(),
            )
        );
    }

    #[test]
    fn a_user_namespace_keeps_every_id_and_row_across_reseeds() {
        let store = Store::seeded();
        {
            let db = store.open();
            assert_eq!(upload_user(&db, ACME), 1);
        }
        let before = store.snapshot();
        assert_eq!(before.predicates_in("acme").len(), 2);
        for _ in 0..2 {
            drop(store.open());
            assert_eq!(store.snapshot(), before);
        }
    }

    #[test]
    fn a_user_predicate_named_like_a_system_one_is_a_separate_row_that_never_conflicts() {
        let store = Store::seeded();
        {
            let db = store.open();
            upload_user(&db, ACME);
        }
        drop(store.open());

        let db = store.open();
        let rtxn = db.read_txn().unwrap();
        let system = predicate_lookup_by_qname(&rtxn, DeclScope::base(BRAIN), "holds")
            .unwrap()
            .unwrap();
        let user = predicate_lookup_by_qname(&rtxn, DeclScope::base("acme"), "holds")
            .unwrap()
            .unwrap();
        assert_eq!(system.id, PredicateId(1));
        assert_ne!(user.id, system.id);
        assert_eq!(system.kind_constraint, Some(StatementKind::Fact));
        assert_eq!(user.kind_constraint, Some(StatementKind::Preference));
    }

    #[test]
    fn a_system_item_backfilled_after_user_uploads_takes_an_id_above_every_user_id() {
        let store = Store::seeded();
        {
            let db = store.open();
            upload_user(&db, ACME);
        }
        store.edit(|wtxn| {
            remove_predicate(wtxn, HOLDS);
            remove_relation_type(wtxn, RELATED_TO);
        });
        let before = store.snapshot();
        let user_predicate_ids: Vec<u32> = before
            .predicates_in("acme")
            .iter()
            .map(|(k, _)| *k)
            .collect();
        let user_relation_ids: Vec<u32> = before
            .relation_types_in("acme")
            .iter()
            .map(|(k, _)| *k)
            .collect();
        drop(store.open());

        let after = store.snapshot();
        assert_eq!(after.predicates_in("acme"), before.predicates_in("acme"));
        assert_eq!(
            after.relation_types_in("acme"),
            before.relation_types_in("acme")
        );
        let holds = store.raw_read(holds_id).unwrap();
        let related_to = store.raw_read(related_to_id).unwrap();
        assert!(user_predicate_ids.iter().all(|&id| holds > id));
        assert!(user_relation_ids.iter().all(|&id| related_to > id));
        assert_eq!(holds, 4, "ids 1-3 were handed out before");
        assert_eq!(related_to, 3, "ids 1-2 were handed out before");
    }

    #[test]
    fn a_refused_reconciliation_leaves_user_rows_untouched() {
        let store = Store::seeded();
        {
            let db = store.open();
            upload_user(&db, ACME);
        }
        store.edit(|wtxn| {
            rewrite_predicate(wtxn, 1, |row| row.is_stateful = true);
        });
        let before = store.snapshot();
        assert_predicate_conflict(&store.open_err(), HOLDS, 1);
        assert_eq!(store.snapshot(), before);
        assert_eq!(
            store.raw_read(|rtxn| schema_active(rtxn, DeclScope::base("acme")).unwrap()),
            Some(1)
        );
    }
}

// ---------------------------------------------------------------------------
// The stored `brain` schema document.
// ---------------------------------------------------------------------------

mod stored_document {
    use super::*;

    #[test]
    fn reconciliation_never_rewrites_the_stored_brain_document() {
        let store = Store::seeded();
        // An older build's document that did not declare brain:holds.
        store.edit(|wtxn| {
            let mut t = wtxn.open_table(SCHEMA_VERSIONS_TABLE).unwrap();
            let mut row = t.get(&(BRAIN, SPACE_BASE, 1u32)).unwrap().unwrap().value();
            let mut doc = parse_schema(SYSTEM_SCHEMA_SOURCE).unwrap();
            doc.items
                .retain(|item| !matches!(item, SchemaItem::Predicate(p) if p.name == "holds"));
            row.source = serde_json::to_vec(&doc).unwrap();
            t.insert(&(BRAIN, SPACE_BASE, 1u32), &row).unwrap();
        });
        let before = store.snapshot();
        drop(store.open());
        assert_eq!(store.snapshot().schema_versions, before.schema_versions);

        let db = store.open();
        let rtxn = db.read_txn().unwrap();
        let doc = active_schema_ast(&rtxn, DeclScope::base(BRAIN))
            .unwrap()
            .unwrap();
        assert!(
            !doc.items
                .iter()
                .any(|item| matches!(item, SchemaItem::Predicate(p) if p.name == "holds")),
            "the stored document stays as the older build wrote it"
        );
        assert_eq!(holds_id(&rtxn), Some(1), "the registry row is the seed's");
        assert_eq!(extractor_list(&rtxn).unwrap().len(), 2);
    }
}
